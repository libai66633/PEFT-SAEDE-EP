import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
import sys
import json
import time
import queue
import threading
import subprocess
import numpy as np
import pandas as pd

sys.path.insert(0, "./workspace/scripts")
from surrogates_and_saede import (
    generate_orthogonal_lhs_doe,
    benchmark_surrogates_cv,
    compute_sobol_sensitivity,
    propose_random_batch,
    propose_optuna_tpe_batch,
    propose_gp_ei_batch,
    propose_saede_ep_batch,
    propose_individual_surrogate_champions,
    cfg_signature,
    exact_trainable_params_biomistral,
)

BASE_V2 = "./workspace"
PYTHON_BIN = "./raw_workspace/venv/bin/python"
WORKER_SCRIPT = os.path.join(BASE_V2, "scripts", "worker_peft.py")
STATS_SCRIPT = os.path.join(BASE_V2, "scripts", "analyze_svd_and_stats.py")
RES_DIR = os.path.join(BASE_V2, "results")
LOG_DIR = os.path.join(BASE_V2, "logs")
CKPT_DIR = os.path.join(BASE_V2, "checkpoints")

# STRICTLY PINNED TO HEALTHY GPUs 1, 2, 3 ONLY (GPU 0 hardware-faulty, NEVER TOUCH GPU 0!)
ALLOWED_GPUS = [1, 2, 3]


def log(msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)


def update_status(phase: str, detail: dict):
    st_path = os.path.join(LOG_DIR, "orchestrator_status.json")
    payload = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "allowed_gpus": ALLOWED_GPUS,
        "current_phase": phase,
        "detail": detail,
    }
    with open(st_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def is_job_done(out_json: str) -> bool:
    if not os.path.exists(out_json):
        return False
    try:
        with open(out_json, "r", encoding="utf-8") as f:
            d = json.load(f)
        return d.get("status") == "ok"
    except Exception:
        return False


def run_job_batch_3gpu(jobs: list, phase_label: str) -> list:
    """
    Execute a list of job dicts concurrently on GPUs [1, 2, 3], 1 job per GPU,
    skipping already-completed JSONs automatically (100% crash-resumable).
    """
    pending = []
    results = []
    for jb in jobs:
        if is_job_done(jb["out_json"]):
            with open(jb["out_json"], "r", encoding="utf-8") as f:
                results.append(json.load(f))
            log(f"[SKIP-DONE] {jb['trial_name']}")
        else:
            pending.append(jb)

    if not pending:
        log(f"[{phase_label}] All {len(jobs)} jobs already completed!")
        return results

    # Longest-Processing-Time-First (LPT) ordering to minimize multi-GPU tail straggler idle time
    def est_cost(jb):
        if jb["mode"] == "zero_shot":
            return 0.1
        mode_w = 3.2 if jb["mode"] == "DoRA" else 1.0
        return mode_w * float(jb.get("epochs", 2))

    pending.sort(key=est_cost, reverse=True)
    log(f"[{phase_label}] Launching {len(pending)} pending jobs across GPUs {ALLOWED_GPUS} ({len(results)} skipped, LPT-sorted).")
    job_q = queue.Queue()
    for jb in pending:
        job_q.put(jb)

    lock = threading.Lock()
    failures = []

    def gpu_worker(gpu_id: int):
        while True:
            try:
                jb = job_q.get_nowait()
            except queue.Empty:
                return
            tname = jb["trial_name"]
            log_file = os.path.join(LOG_DIR, f"{phase_label}_{tname}_gpu{gpu_id}.log")
            # Automatically enforce OOM-proof microbatch size with STRICT CONSTANT effective_batch_size = 16
            is_heavy = (jb.get("model", "biomistral") == "qwen3") or (jb["mode"] == "DoRA")
            bs = jb.get("batch_size", 4 if is_heavy else 8)
            ga = jb.get("grad_accum", 4 if is_heavy else 2)
            assert bs * ga == 16, f"Effective batch size must be 16, got {bs}x{ga}"
            ebs = jb.get("eval_batch_size", 16 if jb.get("model", "biomistral") == "qwen3" else 32)
            cmd = [
                PYTHON_BIN, WORKER_SCRIPT,
                "--trial_name", tname,
                "--phase", phase_label,
                "--optimizer_source", jb.get("optimizer_source", phase_label),
                "--model", jb.get("model", "biomistral"),
                "--mode", jb["mode"],
                "--rank", str(jb.get("rank", 16)),
                "--alpha", str(jb.get("alpha", 32.0)),
                "--lr", str(jb.get("lr", 5e-5)),
                "--epochs", str(jb.get("epochs", 2)),
                "--max_grad_norm", str(jb.get("max_grad_norm", 1.0)),
                "--batch_size", str(bs),
                "--grad_accum", str(ga),
                "--eval_batch_size", str(ebs),
                "--max_train_samples", str(jb.get("max_train_samples", 6000)),
                "--seed", str(jb.get("seed", 42)),
                "--use_gc", str(jb.get("use_gc", 1)),
                "--out_json", jb["out_json"],
            ]
            if jb.get("track_curves", False):
                cmd.append("--track_curves")
            if jb.get("eval_locked_test", False):
                cmd.append("--eval_locked_test")
            if jb.get("save_adapter_dir"):
                cmd.extend(["--save_adapter_dir", jb["save_adapter_dir"]])
            if jb.get("predicted_val_acc") is not None:
                cmd.extend(["--predicted_val_acc", str(jb["predicted_val_acc"])])
            if jb.get("predicted_val_std") is not None:
                cmd.extend(["--predicted_val_std", str(jb["predicted_val_std"])])

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            env["OMP_NUM_THREADS"] = "4"
            env["OPENBLAS_NUM_THREADS"] = "4"
            env["MKL_NUM_THREADS"] = "4"
            env["NUMEXPR_NUM_THREADS"] = "4"
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

            log(f"[GPU {gpu_id} START] {tname} ({jb['mode']} r={jb.get('rank')} a={jb.get('alpha')} lr={jb.get('lr',0):.2e} ep={jb.get('epochs')})")
            with open(log_file, "w", encoding="utf-8") as lf:
                try:
                    proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=43200)
                    rc = proc.returncode
                except subprocess.TimeoutExpired:
                    lf.write("\n[TIMEOUT] Worker exceeded 12h limit and was terminated.\n")
                    rc = -9

            if rc == 0 and is_job_done(jb["out_json"]):
                with open(jb["out_json"], "r", encoding="utf-8") as f:
                    rec = json.load(f)
                with lock:
                    results.append(rec)
                va = rec["val_metrics"]["acc_gen"]
                log(f"[GPU {gpu_id} DONE]  {tname} -> ValGen={va:.2f}% ({rec['train_time_sec']/60:.1f}m)")
            else:
                with lock:
                    failures.append((tname, gpu_id, rc, log_file))
                log(f"[GPU {gpu_id} FAIL]  {tname} rc={rc} (see {log_file})")
            job_q.task_done()

    threads = [threading.Thread(target=gpu_worker, args=(g,), daemon=True) for g in ALLOWED_GPUS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if failures:
        log(f"[{phase_label}] WARNING: {len(failures)} job(s) failed: {failures}")
    return results


def rec_to_cfg(rec: dict) -> dict:
    return {
        "mode": rec["mode"],
        "rank": int(rec["rank"]),
        "alpha": float(rec["alpha"]),
        "lr": float(rec["learning_rate"]),
        "epochs": int(rec["epochs"]),
        "max_grad_norm": float(rec["max_grad_norm"]),
    }


def main():
    os.makedirs(RES_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)

    # =========================================================================
    # PHASE 0 + PHASE 1 (WP2-DOE) MERGED QUEUE (Zero idle barrier on GPU 3!)
    # =========================================================================
    update_status("phase0_and_wp2_doe", {"step": "Zero-Shot + Default PEFT + 36-Run Orthogonal LHS DOE (3-GPU CUDA 1,2,3)"})
    p0_dir = os.path.join(RES_DIR, "phase0_baselines")
    doe_dir = os.path.join(RES_DIR, "wp2_doe")
    os.makedirs(p0_dir, exist_ok=True)
    os.makedirs(doe_dir, exist_ok=True)

    p0_jobs = [
        {
            "trial_name": "zero_shot_biomistral",
            "model": "biomistral",
            "mode": "zero_shot",
            "eval_locked_test": True,
            "out_json": os.path.join(p0_dir, "zero_shot_biomistral.json"),
        },
        {
            "trial_name": "zero_shot_qwen3",
            "model": "qwen3",
            "mode": "zero_shot",
            "eval_batch_size": 16,
            "eval_locked_test": True,
            "out_json": os.path.join(p0_dir, "zero_shot_qwen3.json"),
        },
        {
            "trial_name": "default_lora_r16_a32_lr5e5",
            "optimizer_source": "Default_Heuristic",
            "model": "biomistral",
            "mode": "LoRA",
            "rank": 16,
            "alpha": 32.0,
            "lr": 5.0e-5,
            "epochs": 2,
            "max_grad_norm": 1.0,
            "seed": 42,
            "eval_locked_test": False,
            "out_json": os.path.join(p0_dir, "default_lora_r16_a32_lr5e5.json"),
        },
        {
            "trial_name": "default_dora_r16_a32_lr3e5",
            "optimizer_source": "Default_Heuristic",
            "model": "biomistral",
            "mode": "DoRA",
            "rank": 16,
            "alpha": 32.0,
            "lr": 3.0e-5,
            "epochs": 2,
            "max_grad_norm": 1.0,
            "seed": 42,
            "eval_locked_test": False,
            "out_json": os.path.join(p0_dir, "default_dora_r16_a32_lr3e5.json"),
        },
    ]

    doe_cfgs = generate_orthogonal_lhs_doe(n_samples=36, seed=2026)
    doe_jobs = []
    for idx, c in enumerate(doe_cfgs, start=1):
        tname = f"doe_{idx:02d}_{c['mode']}_r{c['rank']}_a{int(c['alpha'])}_ep{c['epochs']}"
        doe_jobs.append({
            "trial_name": tname,
            "optimizer_source": "LHS_DOE",
            "model": "biomistral",
            **c,
            "seed": 42,
            "eval_locked_test": False,
            "out_json": os.path.join(doe_dir, f"{tname}.json"),
        })

    # Pre-queue 2 independent ~2.7h WP4B runs alongside final ~3.1h DOE straggler so GPUs 2 & 3 do useful work immediately!
    wp4_dir = os.path.join(RES_DIR, "wp4_ablations")
    os.makedirs(wp4_dir, exist_ok=True)
    early_wp4_fillers = [
        {
            "trial_name": "wp4b_step_G1_LoRA_scale1x",
            "optimizer_source": "WP4B_StepSize_Matched_Ablation",
            "model": "biomistral", "mode": "LoRA", "rank": 32, "alpha": 32.0,
            "lr": 3.0e-5, "epochs": 2, "max_grad_norm": 1.0, "seed": 42,
            "track_curves": True, "eval_locked_test": False,
            "save_adapter_dir": os.path.join(CKPT_DIR, "wp4b_step_G1_LoRA_scale1x"),
            "out_json": os.path.join(wp4_dir, "wp4b_step_G1_LoRA_scale1x.json"),
        },
        {
            "trial_name": "wp4b_step_G2_rsLoRA_scale5p66x",
            "optimizer_source": "WP4B_StepSize_Matched_Ablation",
            "model": "biomistral", "mode": "rsLoRA", "rank": 32, "alpha": 32.0,
            "lr": 3.0e-5, "epochs": 2, "max_grad_norm": 1.0, "seed": 42,
            "track_curves": True, "eval_locked_test": False,
            "save_adapter_dir": os.path.join(CKPT_DIR, "wp4b_step_G2_rsLoRA_scale5p66x"),
            "out_json": os.path.join(wp4_dir, "wp4b_step_G2_rsLoRA_scale5p66x.json"),
        },
    ]

    combined_p0_p1 = run_job_batch_3gpu(p0_jobs + doe_jobs + early_wp4_fillers, "phase0_and_wp2_doe")
    doe_results = sorted([r for r in combined_p0_p1 if r["trial_name"].startswith("doe_")], key=lambda r: r["trial_name"])

    # Export clean DOE CSV
    doe_rows = []
    for r in doe_results:
        doe_rows.append({
            "trial_name": r["trial_name"],
            "mode": r["mode"],
            "rank": r["rank"],
            "alpha": r["alpha"],
            "effective_scaling": r["effective_scaling"],
            "learning_rate": r["learning_rate"],
            "effective_step_scale": r["effective_step_scale"],
            "epochs": r["epochs"],
            "max_grad_norm": r["max_grad_norm"],
            "trainable_params": r["trainable_params"],
            "val_acc_gen": r["val_metrics"]["acc_gen"],
            "val_acc_lik": r["val_metrics"]["acc_lik"],
            "final_train_loss": r["final_train_loss"],
            "sft_val_loss": r["sft_val_loss"],
            "sft_val_ppl": r["sft_val_ppl"],
            "train_time_sec": r["train_time_sec"],
        })
    df_doe = pd.DataFrame(doe_rows)
    df_doe.to_csv(os.path.join(RES_DIR, "wp2_doe_results.csv"), index=False)
    log(f"[WP2-DOE] Completed {len(doe_results)} LHS runs. Best DOE Val={df_doe['val_acc_gen'].max():.2f}%")

    # =========================================================================
    # PHASE 2 (WP2-CV & Sobol): Offline 5x5 CV for all 9 Surrogates + SALib Sobol
    # =========================================================================
    update_status("wp2_phase2_cv_sobol", {"surrogates": 9})
    base_cfgs = [rec_to_cfg(r) for r in doe_results]
    base_y = np.array([r["val_metrics"]["acc_gen"] for r in doe_results], dtype=float)
    cv_json_p = os.path.join(RES_DIR, "wp2_surrogate_cv_benchmark.json")
    sobol_json_p = os.path.join(RES_DIR, "wp2_sobol_sensitivity.json")
    if not os.path.exists(cv_json_p):
        benchmark_surrogates_cv(
            base_cfgs, base_y,
            out_json=cv_json_p,
            out_oof_csv=os.path.join(RES_DIR, "wp2_surrogate_cv_oof_predictions.csv"),
            seed=2026,
        )
    if not os.path.exists(sobol_json_p):
        compute_sobol_sensitivity(
            base_cfgs, base_y,
            out_json=sobol_json_p,
            seed=2026,
        )
    log("[WP2-CV] 5x5 Repeated CV across 9 surrogates & SALib Sobol analysis ready.")

    # =========================================================================
    # PHASE 3 (WP2-HPO Equal-Budget Comparison): +12 runs (4 rounds x 3 GPUs) EACH
    # Optimizers: Random Search, Optuna TPE, Standard GP-EI, Iterative SAEDE-EP
    # Plus 9-Surrogate Individual Calibration Nominations
    # =========================================================================
    hpo_dir = os.path.join(RES_DIR, "wp2_hpo_comparison")
    os.makedirs(hpo_dir, exist_ok=True)
    doe_gpu_hours = float(df_doe["train_time_sec"].sum() / 3600.0)
    doe_best_val = float(df_doe["val_acc_gen"].max())
    doe_sigs = set(cfg_signature(c) for c in base_cfgs)

    trace_rows = []
    optimizer_winners = {}

    # Helper to append DOE baseline points to trace
    def append_doe_trace(opt_name):
        cum_h = 0.0
        best_v = 0.0
        for idx_r, r in enumerate(doe_results, start=1):
            cum_h += r["train_time_sec"] / 3600.0
            best_v = max(best_v, r["val_metrics"]["acc_gen"])
            trace_rows.append({
                "optimizer": opt_name,
                "eval_idx": idx_r,
                "stage": "shared_lhs_doe",
                "trial_name": r["trial_name"],
                "val_acc_gen": r["val_metrics"]["acc_gen"],
                "best_val_acc_so_far": best_v,
                "train_gpu_hours": r["train_time_sec"] / 3600.0,
                "cum_gpu_hours": cum_h,
            })
        return cum_h, best_v

    # 3A. Random Search (+9 runs = 45 total budget, aligned with 3 GPUs x 3 rounds)
    update_status("wp2_hpo_random", {"budget": 45})
    rand_sigs = set(doe_sigs)
    rand_props = propose_random_batch(9, rand_sigs, seed=3001)
    rand_jobs = []
    for k, item in enumerate(rand_props, start=1):
        c = item["cfg"]
        tname = f"hpo_random_{k:02d}_{c['mode']}_r{c['rank']}_a{int(c['alpha'])}"
        rand_jobs.append({
            "trial_name": tname,
            "optimizer_source": "Random_Search",
            **c,
            "seed": 42,
            "eval_locked_test": False,
            "out_json": os.path.join(hpo_dir, f"{tname}.json"),
        })
    rand_res = sorted(run_job_batch_3gpu(rand_jobs, "wp2_hpo_random"), key=lambda r: r["trial_name"])
    cum_h, best_v = append_doe_trace("Random_Search")
    for k, r in enumerate(rand_res, start=len(doe_results) + 1):
        cum_h += r["train_time_sec"] / 3600.0
        best_v = max(best_v, r["val_metrics"]["acc_gen"])
        trace_rows.append({
            "optimizer": "Random_Search", "eval_idx": k, "stage": "adaptive",
            "trial_name": r["trial_name"], "val_acc_gen": r["val_metrics"]["acc_gen"],
            "best_val_acc_so_far": best_v, "train_gpu_hours": r["train_time_sec"] / 3600.0, "cum_gpu_hours": cum_h,
        })
    optimizer_winners["Random_Search"] = max(doe_results + rand_res, key=lambda r: r["val_metrics"]["acc_gen"])

    # 3B. Optuna TPE (3 iterative rounds x 3 GPUs = +9 runs, total budget = 45)
    tpe_hist_cfgs = list(base_cfgs)
    tpe_hist_y = list(base_y)
    tpe_sigs = set(doe_sigs)
    tpe_all_res = []
    cum_h, best_v = append_doe_trace("Optuna_TPE")
    for rnd in range(1, 4):
        update_status("wp2_hpo_optuna_tpe", {"round": rnd, "of": 3})
        props = propose_optuna_tpe_batch(3, tpe_hist_cfgs, np.array(tpe_hist_y), tpe_sigs, seed=4000 + rnd * 13)
        r_jobs = []
        for slot, item in enumerate(props, start=1):
            c = item["cfg"]
            tname = f"hpo_tpe_r{rnd}_s{slot}_{c['mode']}_r{c['rank']}_a{int(c['alpha'])}"
            r_jobs.append({
                "trial_name": tname, "optimizer_source": "Optuna_TPE", **c,
                "seed": 42, "eval_locked_test": False,
                "out_json": os.path.join(hpo_dir, f"{tname}.json"),
            })
        batch_res = sorted(run_job_batch_3gpu(r_jobs, f"wp2_hpo_tpe_r{rnd}"), key=lambda r: r["trial_name"])
        for r in batch_res:
            tpe_all_res.append(r)
            tpe_hist_cfgs.append(rec_to_cfg(r))
            tpe_hist_y.append(r["val_metrics"]["acc_gen"])
            cum_h += r["train_time_sec"] / 3600.0
            best_v = max(best_v, r["val_metrics"]["acc_gen"])
            trace_rows.append({
                "optimizer": "Optuna_TPE", "eval_idx": len(tpe_hist_y), "stage": f"round_{rnd}",
                "trial_name": r["trial_name"], "val_acc_gen": r["val_metrics"]["acc_gen"],
                "best_val_acc_so_far": best_v, "train_gpu_hours": r["train_time_sec"] / 3600.0, "cum_gpu_hours": cum_h,
            })
    optimizer_winners["Optuna_TPE"] = max(doe_results + tpe_all_res, key=lambda r: r["val_metrics"]["acc_gen"])

    # 3C. Standard GP-EI Bayesian Optimization (3 iterative rounds x 3 GPUs = +9 runs, total budget = 45)
    gp_hist_cfgs = list(base_cfgs)
    gp_hist_y = list(base_y)
    gp_sigs = set(doe_sigs)
    gp_all_res = []
    cum_h, best_v = append_doe_trace("Standard_GP_EI")
    for rnd in range(1, 4):
        update_status("wp2_hpo_gp_ei", {"round": rnd, "of": 3})
        props = propose_gp_ei_batch(3, gp_hist_cfgs, np.array(gp_hist_y), gp_sigs, seed=5000 + rnd * 17)
        r_jobs = []
        for slot, item in enumerate(props, start=1):
            c = item["cfg"]
            tname = f"hpo_gpei_r{rnd}_s{slot}_{c['mode']}_r{c['rank']}_a{int(c['alpha'])}"
            r_jobs.append({
                "trial_name": tname, "optimizer_source": "Standard_GP_EI", **c,
                "predicted_val_acc": item["pred_mu"], "predicted_val_std": item["pred_std"],
                "seed": 42, "eval_locked_test": False,
                "out_json": os.path.join(hpo_dir, f"{tname}.json"),
            })
        batch_res = sorted(run_job_batch_3gpu(r_jobs, f"wp2_hpo_gpei_r{rnd}"), key=lambda r: r["trial_name"])
        for r in batch_res:
            gp_all_res.append(r)
            gp_hist_cfgs.append(rec_to_cfg(r))
            gp_hist_y.append(r["val_metrics"]["acc_gen"])
            cum_h += r["train_time_sec"] / 3600.0
            best_v = max(best_v, r["val_metrics"]["acc_gen"])
            trace_rows.append({
                "optimizer": "Standard_GP_EI", "eval_idx": len(gp_hist_y), "stage": f"round_{rnd}",
                "trial_name": r["trial_name"], "val_acc_gen": r["val_metrics"]["acc_gen"],
                "best_val_acc_so_far": best_v, "train_gpu_hours": r["train_time_sec"] / 3600.0, "cum_gpu_hours": cum_h,
            })
    optimizer_winners["Standard_GP_EI"] = max(doe_results + gp_all_res, key=lambda r: r["val_metrics"]["acc_gen"])

    # 3D. Proposed Iterative SAEDE-EP (3 iterative rounds x 3 GPUs = +9 runs, total budget = 45)
    sa_hist_cfgs = list(base_cfgs)
    sa_hist_y = list(base_y)
    sa_sigs = set(doe_sigs)
    sa_all_res = []
    cum_h, best_v = append_doe_trace("SAEDE_EP")
    for rnd in range(1, 4):
        update_status("wp2_hpo_saede_ep", {"round": rnd, "of": 3})
        props = propose_saede_ep_batch(3, sa_hist_cfgs, np.array(sa_hist_y), sa_sigs, round_idx=rnd, seed=6000 + rnd * 29)
        r_jobs = []
        for slot, item in enumerate(props, start=1):
            c = item["cfg"]
            tag = item["tag"]
            tname = f"hpo_saede_r{rnd}_s{slot}_{tag}_{c['mode']}_r{c['rank']}_a{int(c['alpha'])}"
            r_jobs.append({
                "trial_name": tname, "optimizer_source": f"SAEDE_EP_{tag}", **c,
                "predicted_val_acc": item["pred_mu"], "predicted_val_std": item["pred_std"],
                "seed": 42, "eval_locked_test": False,
                "out_json": os.path.join(hpo_dir, f"{tname}.json"),
            })
        batch_res = sorted(run_job_batch_3gpu(r_jobs, f"wp2_hpo_saede_r{rnd}"), key=lambda r: r["trial_name"])
        for r in batch_res:
            sa_all_res.append(r)
            sa_hist_cfgs.append(rec_to_cfg(r))
            sa_hist_y.append(r["val_metrics"]["acc_gen"])
            cum_h += r["train_time_sec"] / 3600.0
            best_v = max(best_v, r["val_metrics"]["acc_gen"])
            trace_rows.append({
                "optimizer": "SAEDE_EP", "eval_idx": len(sa_hist_y), "stage": f"round_{rnd}",
                "trial_name": r["trial_name"], "val_acc_gen": r["val_metrics"]["acc_gen"],
                "best_val_acc_so_far": best_v, "train_gpu_hours": r["train_time_sec"] / 3600.0, "cum_gpu_hours": cum_h,
            })
    optimizer_winners["SAEDE_EP"] = max(doe_results + sa_all_res, key=lambda r: r["val_metrics"]["acc_gen"])

    # Distinct adaptive winners per optimizer + overall DOE champion (avoid duplicate re-runs when shared DOE holds global max)
    optimizer_winners["DOE_Champ"] = max(doe_results, key=lambda r: r["val_metrics"]["acc_gen"])
    optimizer_winners["Random_Adaptive"] = max(rand_res, key=lambda r: r["val_metrics"]["acc_gen"])
    optimizer_winners["TPE_Adaptive"] = max(tpe_all_res, key=lambda r: r["val_metrics"]["acc_gen"])
    optimizer_winners["GPEI_Adaptive"] = max(gp_all_res, key=lambda r: r["val_metrics"]["acc_gen"])
    optimizer_winners["SAEDE_Adaptive"] = max(sa_all_res, key=lambda r: r["val_metrics"]["acc_gen"])

    # 3E. Individual 9-Surrogate Predicted-vs-Observed Calibration Verification (complete transparent reporting!)
    update_status("wp2_surrogate_calibration", {"surrogates": 9})
    cal_dir = os.path.join(RES_DIR, "wp2_surrogate_calibration")
    os.makedirs(cal_dir, exist_ok=True)
    cal_sigs = set(doe_sigs)
    cal_props = propose_individual_surrogate_champions(base_cfgs, base_y, cal_sigs, seed=7000)
    cal_jobs = []
    for idx_s, item in enumerate(cal_props, start=1):
        c = item["cfg"]
        sname = item["surrogate"]
        tname = f"cal_{idx_s:02d}_{sname}_{c['mode']}_r{c['rank']}_a{int(c['alpha'])}"
        cal_jobs.append({
            "trial_name": tname, "optimizer_source": sname, **c,
            "predicted_val_acc": item["pred_mu"], "predicted_val_std": item["pred_std"],
            "seed": 42, "eval_locked_test": False,
            "out_json": os.path.join(cal_dir, f"{tname}.json"),
        })
    run_job_batch_3gpu(cal_jobs, "wp2_surrogate_calibration")

    pd.DataFrame(trace_rows).to_csv(os.path.join(RES_DIR, "wp2_hpo_equal_budget_traces.csv"), index=False)

    # =========================================================================
    # PHASE 4 (WP3): Multi-Seed Confirmation (3 Seeds) + LOCKED-TEST ONE-SHOT EVAL
    # =========================================================================
    update_status("wp3_multiseed_locked_test", {"seeds": [42, 123, 2026]})
    wp3_dir = os.path.join(RES_DIR, "wp3_multiseed_locked_test")
    os.makedirs(wp3_dir, exist_ok=True)

    final_candidates = {
        "doe_champ_dora_r8": rec_to_cfg(optimizer_winners["DOE_Champ"]),
        "default_lora_r16": {"mode": "LoRA", "rank": 16, "alpha": 32.0, "lr": 5.0e-5, "epochs": 2, "max_grad_norm": 1.0},
        "random_adaptive_best": rec_to_cfg(optimizer_winners["Random_Adaptive"]),
        "optuna_tpe_adaptive_best": rec_to_cfg(optimizer_winners["TPE_Adaptive"]),
        "gpei_adaptive_best": rec_to_cfg(optimizer_winners["GPEI_Adaptive"]),
        "saede_adaptive_best": rec_to_cfg(optimizer_winners["SAEDE_Adaptive"]),
    }
    with open(os.path.join(wp3_dir, "locked_final_configs.json"), "w", encoding="utf-8") as f:
        json.dump(final_candidates, f, indent=2)

    wp3_jobs = []
    for cname, cfg in final_candidates.items():
        for seed in [42, 123, 2026]:
            tname = f"{cname}_seed{seed}"
            wp3_jobs.append({
                "trial_name": tname,
                "optimizer_source": cname,
                "model": "biomistral",
                **cfg,
                "seed": seed,
                "track_curves": (seed == 42),
                "eval_locked_test": True,
                "save_adapter_dir": os.path.join(CKPT_DIR, f"wp3_{tname}"),
                "out_json": os.path.join(wp3_dir, f"{tname}.json"),
            })
    run_job_batch_3gpu(wp3_jobs, "wp3_multiseed_locked_test")
    # Incremental stats & figures immediately after WP3
    env_st = os.environ.copy()
    env_st["CUDA_VISIBLE_DEVICES"] = str(ALLOWED_GPUS[0])
    subprocess.run([PYTHON_BIN, STATS_SCRIPT], env=env_st, check=False)

    # =========================================================================
    # PHASE 5 (WP4): Controlled Rank Sweep (15) + rsLoRA Step-Size Matched Ablation (6)
    # =========================================================================
    update_status("wp4_controlled_ablations", {"n_runs": 21})
    wp4_dir = os.path.join(RES_DIR, "wp4_ablations")
    os.makedirs(wp4_dir, exist_ok=True)

    wp4_jobs = []
    # 4A: Strictly Controlled Rank Sweep (fixed alpha=2*r, lr=3e-5, epochs=2, gn=1.0, seed=42)
    for mode in ["LoRA", "DoRA", "rsLoRA"]:
        for r in [4, 8, 16, 32, 64]:
            tname = f"wp4a_rank_{mode}_r{r}"
            wp4_jobs.append({
                "trial_name": tname,
                "optimizer_source": "WP4A_Controlled_Rank_Sweep",
                "model": "biomistral",
                "mode": mode,
                "rank": r,
                "alpha": float(2 * r),
                "lr": 3.0e-5,
                "epochs": 2,
                "max_grad_norm": 1.0,
                "seed": 42,
                "track_curves": True,
                "eval_locked_test": False,
                "save_adapter_dir": os.path.join(CKPT_DIR, tname),
                "out_json": os.path.join(wp4_dir, f"{tname}.json"),
            })

    # 4B: Effective Step-Size Matched 2x3 Ablation at r=32 (G1-G6)
    sqrt32 = float(np.sqrt(32.0))
    base_lr = 3.0e-5
    step_configs = [
        ("wp4b_step_G1_LoRA_scale1x",          "LoRA",   32, 32.0, base_lr),
        ("wp4b_step_G2_rsLoRA_scale5p66x",     "rsLoRA", 32, 32.0, base_lr),
        ("wp4b_step_G3_rsLoRA_matched1x",      "rsLoRA", 32, 32.0, base_lr / sqrt32),
        ("wp4b_step_G4_LoRA_matched5p66x",     "LoRA",   32, 32.0, base_lr * sqrt32),
        ("wp4b_step_G5_DoRA_scale1x",          "DoRA",   32, 32.0, base_lr),
        ("wp4b_step_G6_DoRA_matched5p66x",     "DoRA",   32, 32.0, base_lr * sqrt32),
    ]
    for tname, mode, r, a, lr in step_configs:
        wp4_jobs.append({
            "trial_name": tname,
            "optimizer_source": "WP4B_StepSize_Matched_Ablation",
            "model": "biomistral",
            "mode": mode,
            "rank": r,
            "alpha": a,
            "lr": lr,
            "epochs": 2,
            "max_grad_norm": 1.0,
            "seed": 42,
            "track_curves": True,
            "eval_locked_test": False,
            "save_adapter_dir": os.path.join(CKPT_DIR, tname),
            "out_json": os.path.join(wp4_dir, f"{tname}.json"),
        })
    run_job_batch_3gpu(wp4_jobs, "wp4_ablations")
    # Incremental SVD + ablation figures immediately after WP4
    env_st = os.environ.copy()
    env_st["CUDA_VISIBLE_DEVICES"] = str(ALLOWED_GPUS[0])
    subprocess.run([PYTHON_BIN, STATS_SCRIPT], env=env_st, check=False)

    # =========================================================================
    # PHASE 6 (WP5): Cross-Architecture Transfer Validation on Qwen3-8B (4 configs x 3 seeds = 12 runs)
    # =========================================================================
    update_status("wp5_qwen3_cross_arch", {"n_runs": 12})
    wp5_dir = os.path.join(RES_DIR, "wp5_qwen3_cross_arch")
    os.makedirs(wp5_dir, exist_ok=True)
    qwen_cfgs = {
        "qwen3_default_lora_r16": {"mode": "LoRA", "rank": 16, "alpha": 32.0, "lr": 5.0e-5, "epochs": 2, "max_grad_norm": 1.0},
        "qwen3_pareto_lora_r4":   {"mode": "LoRA", "rank": 4,  "alpha": 16.0, "lr": 6.5e-5, "epochs": 2, "max_grad_norm": 0.5},
        "qwen3_dora_r32":         {"mode": "DoRA", "rank": 32, "alpha": 64.0, "lr": 3.0e-5, "epochs": 2, "max_grad_norm": 0.5},
        "qwen3_rslora_r32":       {"mode": "rsLoRA", "rank": 32, "alpha": 32.0, "lr": 3.0e-5, "epochs": 2, "max_grad_norm": 0.5},
    }
    wp5_jobs = []
    for cname, cfg in qwen_cfgs.items():
        for seed in [42, 123, 2026]:
            tname = f"{cname}_seed{seed}"
            wp5_jobs.append({
                "trial_name": tname,
                "optimizer_source": "WP5_Cross_Arch_Qwen3",
                "model": "qwen3",
                "batch_size": 4,
                "grad_accum": 4,
                "eval_batch_size": 16,
                **cfg,
                "seed": seed,
                "eval_locked_test": True,
                "out_json": os.path.join(wp5_dir, f"{tname}.json"),
            })
    run_job_batch_3gpu(wp5_jobs, "wp5_qwen3_cross_arch")

    # =========================================================================
    # PHASE 7: Final Statistical Analysis (WP3), SVD Spectral Analysis (WP4C), & Figures (WP7)
    # =========================================================================
    update_status("phase7_stats_svd_figures", {"status": "running"})
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(ALLOWED_GPUS[0])
    subprocess.run([PYTHON_BIN, STATS_SCRIPT], env=env, check=False)

    update_status("ALL_COMPLETED", {"status": "success"})
    log("ALL PHASES (WP0-WP7) COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
