import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
import gc
import re
import json
import math
import time
import random
import argparse
import numpy as np
import torch
torch.set_num_threads(4)

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)

PROMPT_TEMPLATE = (
    "Answer the multiple-choice question based solely on the provided context.\n"
    "Select only ONE correct option by its number. Start your response with 'The correct option is Option X.'\n\n"
    "Question:\n{question}\n\n"
    "Options:\n{options}\n\n"
    "The correct option is:"
)

MODEL_PATHS = {
    "biomistral": "./raw_workspace/BioMistral",
    "qwen3": "./data_root/empathy_qwen_alignment_20261019/Qwen_Qwen3-8B",
}

DATA_DIR = "./workspace/data"


class CachedSFTDataset(Dataset):
    def __init__(self, cache_path, max_samples=None):
        data = torch.load(cache_path, weights_only=False)
        n = len(data["input_ids"]) if max_samples is None else min(max_samples, len(data["input_ids"]))
        self.input_ids = data["input_ids"][:n]
        self.attention_mask = data["attention_mask"][:n]
        self.labels = data["labels"][:n]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate_sft_val_loss(model, val_cache_path, device="cuda:0", batch_size=4):
    was_training = model.training
    gc_enabled = getattr(model, "is_gradient_checkpointing", False)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()
    ds = CachedSFTDataset(val_cache_path)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)
    total_loss = 0.0
    total_tokens = 0
    loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")
    with torch.no_grad():
        for batch in dl:
            max_b = int(batch["attention_mask"].sum(dim=1).max().item())
            max_b = min(batch["input_ids"].shape[1], ((max_b + 7) // 8) * 8)
            input_ids = batch["input_ids"][:, :max_b].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"][:, :max_b].to(device, non_blocking=True)
            labels = batch["labels"][:, :max_b].to(device, non_blocking=True)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            shift_logits = outputs.logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_sum = loss_fct(shift_logits.view(-1, shift_logits.size(-1)).float(), shift_labels.view(-1))
            n_valid = (shift_labels != -100).sum().item()
            if n_valid > 0 and not torch.isnan(loss_sum) and not torch.isinf(loss_sum):
                total_loss += loss_sum.item()
                total_tokens += n_valid
            del outputs, shift_logits
    avg_loss = total_loss / max(1, total_tokens)
    ppl = float(math.exp(min(avg_loss, 20.0)))
    if gc_enabled and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if was_training:
        model.train()
    return float(avg_loss), ppl


def evaluate_mcq_dataset(model, tokenizer, json_path, device="cuda:0", batch_size=32, save_preds_path=None):
    was_training = model.training
    gc_enabled = getattr(model, "is_gradient_checkpointing", False)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    prev_use_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    model.eval()

    with open(json_path, "r", encoding="utf-8") as f:
        bench_data = json.load(f)

    prompts, ground_truths, num_opts_list = [], [], []
    for item in bench_data:
        q_text = item["question"]
        opts_text = "\n".join(item["options"])
        gt_raw = item["answer"].strip().lower()
        gt_m = re.search(r"\d+", gt_raw)
        gt_num = gt_m.group() if gt_m else "1"
        prompts.append(PROMPT_TEMPLATE.format(question=q_text, options=opts_text))
        ground_truths.append(gt_num)
        num_opts_list.append(len(item["options"]))

    # Precompute exact digit token id for next-token log-likelihood scoring after "...The correct option is: Option "
    opt_token_ids = {}
    for k in range(1, 7):
        enc = tokenizer.encode(f"Option {k}", add_special_tokens=False)
        opt_token_ids[k] = [enc[-1]]

    orig_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    correct_gen = 0
    correct_lik = 0
    parse_failures = 0
    per_q = []
    total = len(prompts)

    for i in range(0, total, batch_size):
        b_prompts = prompts[i:i + batch_size]
        b_lik_prompts = [p + " Option " for p in b_prompts]
        b_gt = ground_truths[i:i + batch_size]
        b_nopts = num_opts_list[i:i + batch_size]

        inputs = tokenizer(
            b_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)
        lik_inputs = tokenizer(
            b_lik_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=516,
        ).to(device)
        input_len = inputs.input_ids.shape[1]

        with torch.no_grad():
            # Next-token log-likelihood scoring directly at the digit slot following "...The correct option is: Option "
            fwd_out = model(**lik_inputs, use_cache=False, logits_to_keep=1)
            last_logits = fwd_out.logits[:, -1, :]
            last_probs = torch.softmax(last_logits.float(), dim=-1)
            del fwd_out

            # Greedy generation
            gen_out = model.generate(
                **inputs,
                max_new_tokens=8,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
            )

        gen_texts = tokenizer.batch_decode(gen_out[:, input_len:], skip_special_tokens=True)

        for local_j, (pred_text, gt_num, n_opts) in enumerate(zip(gen_texts, b_gt, b_nopts)):
            pred_clean = pred_text.strip()
            pred_match = re.search(r"\b(?:option\s*)?([1-6])\b", pred_clean.lower())
            if not pred_match:
                pred_match = re.search(r"[1-6]", pred_clean)
            if pred_match:
                pred_num = pred_match.group(1) if pred_match.groups() else pred_match.group()
                pf = 0
            else:
                pred_num = "None"
                pf = 1
                parse_failures += 1

            ok_gen = int(pred_num == gt_num)
            correct_gen += ok_gen

            # Log-likelihood best option among 1..n_opts
            probs_j = last_probs[local_j]
            best_opt, best_sc = 1, -1.0
            for opt_k in range(1, min(6, max(2, n_opts)) + 1):
                sc = sum(probs_j[tid].item() for tid in opt_token_ids[opt_k])
                if sc > best_sc:
                    best_sc = sc
                    best_opt = opt_k
            ok_lik = int(str(best_opt) == gt_num)
            correct_lik += ok_lik

            per_q.append({
                "idx": i + local_j,
                "gt": gt_num,
                "pred_gen": pred_num,
                "correct_gen": ok_gen,
                "pred_lik": str(best_opt),
                "correct_lik": ok_lik,
                "parse_fail": pf,
                "raw_gen": pred_clean[:64],
            })

    tokenizer.padding_side = orig_pad_side
    model.config.use_cache = prev_use_cache
    if gc_enabled and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if was_training:
        model.train()

    if save_preds_path:
        os.makedirs(os.path.dirname(save_preds_path), exist_ok=True)
        with open(save_preds_path, "w", encoding="utf-8") as f:
            json.dump(per_q, f, indent=1, ensure_ascii=False)

    return {
        "acc_gen": (correct_gen / total) * 100.0,
        "correct_gen": correct_gen,
        "acc_lik": (correct_lik / total) * 100.0,
        "correct_lik": correct_lik,
        "parse_failures": parse_failures,
        "parse_fail_rate_pct": (parse_failures / total) * 100.0,
        "total": total,
    }


def load_base_model(model_name, device="cuda:0", use_gc=True):
    model_dir = MODEL_PATHS[model_name]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        quantization_config=bnb_config,
        device_map={"": device},
        trust_remote_code=True,
    )
    if use_gc:
        base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    else:
        base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=False)
    return base_model, tokenizer


def run_worker(args):
    t_start = time.time()
    device = "cuda:0"  # Controlled externally via CUDA_VISIBLE_DEVICES
    set_all_seeds(args.seed)
    torch.cuda.reset_peak_memory_stats()

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    preds_dir = os.path.join(os.path.dirname(args.out_json), "preds")
    os.makedirs(preds_dir, exist_ok=True)

    train_cache = os.path.join(DATA_DIR, f"{args.model}_train_sft.pt")
    sft_val_cache = os.path.join(DATA_DIR, f"{args.model}_sft_val.pt")
    mcq_val_path = os.path.join(DATA_DIR, "mcq_val.json")
    locked_test_path = os.path.join(DATA_DIR, "locked_test_proteinlmbench.json")

    gpu_name = torch.cuda.get_device_name(0)
    print(
        f"[{args.trial_name}] Model={args.model} Mode={args.mode} r={args.rank} alpha={args.alpha} "
        f"lr={args.lr:.3e} ep={args.epochs} gn={args.max_grad_norm} bs={args.batch_size}x{args.grad_accum} "
        f"seed={args.seed} gc={args.use_gc} on {gpu_name}",
        flush=True,
    )

    if args.mode == "zero_shot":
        model, tokenizer = load_base_model(args.model, device=device, use_gc=False)
        sft_val_loss, sft_val_ppl = evaluate_sft_val_loss(model, sft_val_cache, device=device)
        t_ev = time.time()
        val_metrics = evaluate_mcq_dataset(
            model, tokenizer, mcq_val_path, device=device, batch_size=args.eval_batch_size,
            save_preds_path=os.path.join(preds_dir, f"{args.trial_name}_mcq_val.json"),
        )
        test_metrics = None
        if args.eval_locked_test:
            test_metrics = evaluate_mcq_dataset(
                model, tokenizer, locked_test_path, device=device, batch_size=args.eval_batch_size,
                save_preds_path=os.path.join(preds_dir, f"{args.trial_name}_locked_test.json"),
            )
        eval_time = time.time() - t_ev
        res = {
            "status": "ok",
            "trial_name": args.trial_name,
            "model": args.model,
            "mode": "zero_shot",
            "quantization": "4bit_nf4_double_quant_bf16",
            "seed": args.seed,
            "trainable_params": 0,
            "all_params": sum(p.numel() for p in model.parameters()),
            "trainable_pct": 0.0,
            "sft_val_loss": sft_val_loss,
            "sft_val_ppl": sft_val_ppl,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "train_time_sec": 0.0,
            "eval_time_sec": eval_time,
            "total_time_sec": time.time() - t_start,
            "peak_vram_mb": torch.cuda.max_memory_allocated() / 1024**2,
            "gpu_name": gpu_name,
        }
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"[{args.trial_name}] DONE Zero-Shot Val={val_metrics['acc_gen']:.2f}% (Lik={val_metrics['acc_lik']:.2f}%) PPL={sft_val_ppl:.3f}", flush=True)
        return

    base_model, tokenizer = load_base_model(args.model, device=device, use_gc=bool(args.use_gc))
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    peft_kwargs = {
        "r": int(args.rank),
        "lora_alpha": float(args.alpha),
        "lora_dropout": 0.05,
        "target_modules": target_modules,
        "bias": "none",
        "task_type": TaskType.CAUSAL_LM,
        "use_rslora": (args.mode == "rsLoRA"),
        "use_dora": (args.mode == "DoRA"),
    }
    lora_config = LoraConfig(**peft_kwargs)
    model = get_peft_model(base_model, lora_config)
    trainable_params, all_storage_params = model.get_nb_trainable_parameters()
    # Account for 4-bit packed uint8 weights (each uint8 stores 2 logical weights)
    all_params = sum(p.numel() * (2 if hasattr(p, "quant_state") and p.quant_state is not None else 1) for p in model.parameters())
    trainable_pct = 100.0 * trainable_params / all_params
    print(f"[{args.trial_name}] Trainable params: {trainable_params:,} / {all_params:,} ({trainable_pct:.4f}%)", flush=True)

    train_ds = CachedSFTDataset(train_cache, max_samples=args.max_train_samples)
    g = torch.Generator()
    g.manual_seed(args.seed)
    dataloader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        generator=g,
        num_workers=2,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = len(dataloader) // args.grad_accum
    total_opt_steps = steps_per_epoch * int(args.epochs)
    warmup_steps = max(5, int(0.05 * total_opt_steps))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)

    # Checkpoint fractions for learning curve tracking
    curve_fractions = [0.25, 0.50, 0.75, 1.0] if args.track_curves else [1.0]
    curve_log = []
    nan_steps = 0
    opt_step = 0

    model.train()
    t_train0 = time.time()
    final_train_loss = None

    for epoch in range(int(args.epochs)):
        epoch_loss_sum = 0.0
        epoch_valid_batches = 0
        next_frac_idx = 0
        n_batches = len(dataloader)
        optimizer.zero_grad()

        for batch_idx, batch in enumerate(dataloader):
            max_b = int(batch["attention_mask"].sum(dim=1).max().item())
            max_b = min(batch["input_ids"].shape[1], ((max_b + 7) // 8) * 8)
            input_ids = batch["input_ids"][:, :max_b].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"][:, :max_b].to(device, non_blocking=True)
            labels = batch["labels"][:, :max_b].to(device, non_blocking=True)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss

            if torch.isnan(loss) or torch.isinf(loss):
                nan_steps += 1
                optimizer.zero_grad()
                continue

            (loss / args.grad_accum).backward()
            epoch_loss_sum += loss.item()
            epoch_valid_batches += 1

            if (batch_idx + 1) % args.grad_accum == 0 or (batch_idx + 1) == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.max_grad_norm))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_step += 1

            frac_now = (batch_idx + 1) / n_batches
            if next_frac_idx < len(curve_fractions) and frac_now >= curve_fractions[next_frac_idx] - 1e-6:
                f_mark = curve_fractions[next_frac_idx]
                next_frac_idx += 1
                ep_progress = epoch + f_mark
                avg_tr = epoch_loss_sum / max(1, epoch_valid_batches)
                final_train_loss = avg_tr
                # Evaluate SFT val loss at every checkpoint; evaluate MCQ val on curves (except final step evaluated once below)
                is_very_last = (epoch == int(args.epochs) - 1 and f_mark >= 0.999)
                if not is_very_last:
                    sv_loss, sv_ppl = evaluate_sft_val_loss(model, sft_val_cache, device=device)
                    entry = {
                        "epoch_progress": round(ep_progress, 2),
                        "opt_step": opt_step,
                        "train_loss": avg_tr,
                        "sft_val_loss": sv_loss,
                        "sft_val_ppl": sv_ppl,
                        "elapsed_sec": time.time() - t_train0,
                    }
                    if args.track_curves:
                        vm = evaluate_mcq_dataset(model, tokenizer, mcq_val_path, device=device, batch_size=args.eval_batch_size)
                        entry["mcq_val_acc_gen"] = vm["acc_gen"]
                        entry["mcq_val_acc_lik"] = vm["acc_lik"]
                    curve_log.append(entry)
                    print(
                        f"[{args.trial_name} | Ep {ep_progress:.2f}/{args.epochs}] "
                        f"TrLoss={avg_tr:.4f} ValLoss={sv_loss:.4f} PPL={sv_ppl:.3f}"
                        + (f" ValMCQ={entry.get('mcq_val_acc_gen', 0):.2f}%" if args.track_curves else ""),
                        flush=True,
                    )

    train_time = time.time() - t_train0

    # Final evaluation on SFT-Val & MCQ-Val (and Locked Test ONLY if explicitly enabled)
    t_eval0 = time.time()
    final_sv_loss, final_sv_ppl = evaluate_sft_val_loss(model, sft_val_cache, device=device)
    val_metrics = evaluate_mcq_dataset(
        model, tokenizer, mcq_val_path, device=device, batch_size=args.eval_batch_size,
        save_preds_path=os.path.join(preds_dir, f"{args.trial_name}_mcq_val.json"),
    )
    curve_log.append({
        "epoch_progress": float(args.epochs),
        "opt_step": opt_step,
        "train_loss": final_train_loss,
        "sft_val_loss": final_sv_loss,
        "sft_val_ppl": final_sv_ppl,
        "mcq_val_acc_gen": val_metrics["acc_gen"],
        "mcq_val_acc_lik": val_metrics["acc_lik"],
        "elapsed_sec": train_time,
    })

    test_metrics = None
    if args.eval_locked_test:
        test_metrics = evaluate_mcq_dataset(
            model, tokenizer, locked_test_path, device=device, batch_size=args.eval_batch_size,
            save_preds_path=os.path.join(preds_dir, f"{args.trial_name}_locked_test.json"),
        )
    eval_time = time.time() - t_eval0

    saved_adapter_dir = None
    if args.save_adapter_dir:
        os.makedirs(args.save_adapter_dir, exist_ok=True)
        model.save_pretrained(args.save_adapter_dir)
        saved_adapter_dir = args.save_adapter_dir

    eff_scale = (args.alpha / math.sqrt(args.rank)) if args.mode == "rsLoRA" else (args.alpha / args.rank)
    res = {
        "status": "ok",
        "trial_name": args.trial_name,
        "phase": args.phase,
        "optimizer_source": args.optimizer_source,
        "model": args.model,
        "mode": args.mode,
        "rank": int(args.rank),
        "alpha": float(args.alpha),
        "effective_scaling": float(eff_scale),
        "learning_rate": float(args.lr),
        "effective_step_scale": float(eff_scale * args.lr),
        "epochs": int(args.epochs),
        "max_grad_norm": float(args.max_grad_norm),
        "batch_size": int(args.batch_size),
        "grad_accum": int(args.grad_accum),
        "effective_batch_size": int(args.batch_size * args.grad_accum),
        "quantization": "4bit_nf4_double_quant_bf16",
        "seed": int(args.seed),
        "max_train_samples": int(len(train_ds)),
        "optimizer_steps": int(opt_step),
        "nan_steps": int(nan_steps),
        "trainable_params": int(trainable_params),
        "all_params": int(all_params),
        "trainable_pct": float(trainable_pct),
        "final_train_loss": float(final_train_loss) if final_train_loss is not None else None,
        "sft_val_loss": float(final_sv_loss),
        "sft_val_ppl": float(final_sv_ppl),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "learning_curve": curve_log,
        "predicted_val_acc": args.predicted_val_acc,
        "predicted_val_std": args.predicted_val_std,
        "saved_adapter_dir": saved_adapter_dir,
        "train_time_sec": float(train_time),
        "eval_time_sec": float(eval_time),
        "total_time_sec": float(time.time() - t_start),
        "peak_vram_mb": float(torch.cuda.max_memory_allocated() / 1024**2),
        "gpu_name": gpu_name,
    }

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    msg = (
        f"[{args.trial_name}] DONE | ValGen={val_metrics['acc_gen']:.2f}% ({val_metrics['correct_gen']}/{val_metrics['total']}) "
        f"| ValLik={val_metrics['acc_lik']:.2f}% | TrLoss={final_train_loss:.4f} | ValPPL={final_sv_ppl:.3f} "
        f"| Train={train_time/60:.1f}m | PeakVRAM={res['peak_vram_mb']:.0f}MB"
    )
    if test_metrics is not None:
        msg += f" | LOCKED_TEST={test_metrics['acc_gen']:.2f}% ({test_metrics['correct_gen']}/{test_metrics['total']})"
    print(msg, flush=True)

    del model, base_model, optimizer, dataloader, train_ds
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trial_name", type=str, required=True)
    p.add_argument("--phase", type=str, default="general")
    p.add_argument("--optimizer_source", type=str, default="manual")
    p.add_argument("--model", type=str, default="biomistral", choices=["biomistral", "qwen3"])
    p.add_argument("--mode", type=str, default="LoRA", choices=["zero_shot", "LoRA", "rsLoRA", "DoRA"])
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--max_train_samples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use_gc", type=int, default=1)
    p.add_argument("--track_curves", action="store_true")
    p.add_argument("--eval_locked_test", action="store_true")
    p.add_argument("--save_adapter_dir", type=str, default="")
    p.add_argument("--out_json", type=str, required=True)
    p.add_argument("--predicted_val_acc", type=float, default=None)
    p.add_argument("--predicted_val_std", type=float, default=None)
    args = p.parse_args()
    run_worker(args)
