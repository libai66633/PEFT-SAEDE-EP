import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
import gc
import json
import glob
import math
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(4)
from scipy.stats import binomtest, spearmanr
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from transformers import AutoModelForCausalLM, BitsAndBytesConfig
import bitsandbytes.functional as bnbF
from safetensors.torch import load_file as load_safetensors

BASE_V2 = "./workspace"
RES_DIR = os.path.join(BASE_V2, "results")
FIG_DIR = os.path.join(BASE_V2, "figures")
CKPT_DIR = os.path.join(BASE_V2, "checkpoints")
BIOMISTRAL_DIR = "./raw_workspace/BioMistral"

os.makedirs(FIG_DIR, exist_ok=True)


# =============================================================================
# 1. Statistical Testing Suite (WP3: Exact McNemar + Bootstrap CI + Holm-Bonferroni)
# =============================================================================
def load_per_q_correct(preds_path: str, key="correct_gen") -> np.ndarray:
    with open(preds_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return np.array([int(x[key]) for x in data], dtype=int)


def bootstrap_acc_ci(vec: np.ndarray, n_boot=10000, alpha=0.05, seed=2026):
    rng = np.random.default_rng(seed)
    n = len(vec)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = vec[idx].mean(axis=1) * 100.0
    lo = float(np.percentile(means, 100.0 * alpha / 2))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2)))
    return float(vec.mean() * 100.0), lo, hi


def exact_mcnemar_and_paired_boot(vec_a: np.ndarray, vec_b: np.ndarray, n_boot=10000, seed=2026):
    """Compare model A vs model B on identical question set (vec_a - vec_b)."""
    assert len(vec_a) == len(vec_b)
    b_only = int(np.sum((vec_a == 1) & (vec_b == 0)))  # A right, B wrong
    c_only = int(np.sum((vec_a == 0) & (vec_b == 1)))  # A wrong, B right
    agree = float(np.mean(vec_a == vec_b) * 100.0)
    n_disc = b_only + c_only
    if n_disc == 0:
        p_mcnemar = 1.0
    else:
        p_mcnemar = float(binomtest(b_only, n_disc, 0.5, alternative="two-sided").pvalue)

    diff = (vec_a - vec_b).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_diffs = diff[idx].mean(axis=1) * 100.0
    diff_mean = float(diff.mean() * 100.0)
    ci_lo = float(np.percentile(boot_diffs, 2.5))
    ci_hi = float(np.percentile(boot_diffs, 97.5))
    # Two-sided paired permutation p-value
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(diff)))
    perm_diffs = (signs * diff[None, :]).mean(axis=1) * 100.0
    p_perm = float((np.sum(np.abs(perm_diffs) >= abs(diff_mean)) + 1) / (n_boot + 1))

    return {
        "diff_pct": diff_mean,
        "diff_ci95": [ci_lo, ci_hi],
        "a_only_correct": b_only,
        "b_only_correct": c_only,
        "per_question_agreement_pct": agree,
        "mcnemar_exact_p": p_mcnemar,
        "paired_perm_p": p_perm,
    }


def run_wp3_statistical_suite():
    wp3_dir = os.path.join(RES_DIR, "wp3_multiseed_locked_test")
    p0_dir = os.path.join(RES_DIR, "phase0_baselines")
    zs_pred_path = os.path.join(p0_dir, "preds", "zero_shot_biomistral_locked_test.json")
    if not os.path.exists(zs_pred_path) or not os.path.exists(wp3_dir):
        print("[Stats] WP3 results not ready yet; skipping WP3 stats.", flush=True)
        return None

    zs_vec = load_per_q_correct(zs_pred_path)
    zs_acc, zs_lo, zs_hi = bootstrap_acc_ci(zs_vec)

    # Group wp3 trials by config_group (strip _seedXXX)
    groups = {}
    for jf in sorted(glob.glob(os.path.join(wp3_dir, "*.json"))):
        with open(jf, "r", encoding="utf-8") as f:
            rec = json.load(f)
        if rec.get("status") != "ok" or rec.get("test_metrics") is None:
            continue
        tname = rec["trial_name"]
        grp = tname.rsplit("_seed", 1)[0]
        pred_file = os.path.join(wp3_dir, "preds", f"{tname}_locked_test.json")
        if not os.path.exists(pred_file):
            continue
        rec["_test_vec"] = load_per_q_correct(pred_file)
        groups.setdefault(grp, []).append(rec)

    summary = {
        "zero_shot_baseline": {
            "acc_pct": zs_acc,
            "ci95": [zs_lo, zs_hi],
            "correct": int(zs_vec.sum()),
            "total": int(len(zs_vec)),
        },
        "groups": {},
        "pairwise_tests": [],
    }

    grp_maj_vecs = {}
    for grp, recs in groups.items():
        accs = [r["test_metrics"]["acc_gen"] for r in recs]
        lik_accs = [r["test_metrics"]["acc_lik"] for r in recs]
        val_accs = [r["val_metrics"]["acc_gen"] for r in recs]
        ppls = [r["sft_val_ppl"] for r in recs]
        vecs = np.vstack([r["_test_vec"] for r in recs])
        maj_vec = (vecs.mean(axis=0) >= 0.5).astype(int)
        grp_maj_vecs[grp] = maj_vec
        maj_acc, maj_lo, maj_hi = bootstrap_acc_ci(maj_vec)

        per_seed_vs_zs = [exact_mcnemar_and_paired_boot(r["_test_vec"], zs_vec) for r in recs]
        maj_vs_zs = exact_mcnemar_and_paired_boot(maj_vec, zs_vec)

        r0 = recs[0]
        summary["groups"][grp] = {
            "n_seeds": len(recs),
            "seeds": [r["seed"] for r in recs],
            "mode": r0["mode"],
            "rank": r0["rank"],
            "alpha": r0["alpha"],
            "lr": r0["learning_rate"],
            "epochs": r0["epochs"],
            "trainable_params": r0["trainable_params"],
            "trainable_pct": r0["trainable_pct"],
            "val_acc_mean": float(np.mean(val_accs)),
            "val_acc_std": float(np.std(val_accs, ddof=1)) if len(val_accs) > 1 else 0.0,
            "test_acc_mean": float(np.mean(accs)),
            "test_acc_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
            "test_acc_per_seed": [float(a) for a in accs],
            "test_lik_acc_mean": float(np.mean(lik_accs)),
            "sft_val_ppl_mean": float(np.mean(ppls)),
            "majority_vote_test_acc": maj_acc,
            "majority_vote_ci95": [maj_lo, maj_hi],
            "train_time_hours_mean": float(np.mean([r["train_time_sec"] / 3600.0 for r in recs])),
            "vs_zero_shot_majority": maj_vs_zs,
            "vs_zero_shot_per_seed": per_seed_vs_zs,
        }

    # Key pairwise comparisons with Holm-Bonferroni correction
    pairs = []
    for grp in groups.keys():
        pairs.append((grp, "zero_shot_baseline", grp_maj_vecs[grp], zs_vec))
    key_names = list(groups.keys())
    anchors = [g for g in key_names if any(k in g for k in ["doe_champ", "saede_adaptive", "optuna_tpe_adaptive", "saede_champ"])]
    seen_pairs = set()
    for c_name in anchors:
        for other in key_names:
            if other != c_name and (c_name, other) not in seen_pairs and (other, c_name) not in seen_pairs:
                seen_pairs.add((c_name, other))
                pairs.append((c_name, other, grp_maj_vecs[c_name], grp_maj_vecs[other]))

    raw_p = []
    for a_name, b_name, va, vb in pairs:
        res_p = exact_mcnemar_and_paired_boot(va, vb)
        res_p["model_a"] = a_name
        res_p["model_b"] = b_name
        summary["pairwise_tests"].append(res_p)
        raw_p.append(res_p["mcnemar_exact_p"])

    if raw_p:
        reject, p_adj, _, _ = multipletests(raw_p, method="holm")
        for rec, rej, pa in zip(summary["pairwise_tests"], reject, p_adj):
            rec["mcnemar_holm_p"] = float(pa)
            rec["significant_holm_005"] = bool(rej)

    out_path = os.path.join(RES_DIR, "wp3_statistical_tests_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[Stats] Saved WP3 statistical summary -> {out_path}", flush=True)
    return summary


# =============================================================================
# 2. WP4C: SVD Spectral Analysis & Column-Norm / Directional Shift (R1.3)
# =============================================================================
def run_wp4c_svd_analysis(device="cuda:0"):
    ckpt_dirs = sorted(glob.glob(os.path.join(CKPT_DIR, "wp4*")))
    if not ckpt_dirs:
        print("[SVD] No WP4 checkpoints found yet; skipping SVD.", flush=True)
        return None

    print(f"[SVD] Loading base 4-bit BioMistral-7B to dequantize W0 for {len(ckpt_dirs)} checkpoints ...", flush=True)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        BIOMISTRAL_DIR,
        quantization_config=bnb_config,
        device_map={"": device},
    )

    # Sample representative layers across depth (early, middle, late): 0, 7, 15, 23, 31
    sample_layers = [0, 7, 15, 23, 31]
    proj_names = ["self_attn.q_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.down_proj"]

    # Cache dequantized W0 on CPU float32 for sampled layers
    W0_cache = {}
    for l_idx in sample_layers:
        layer = base_model.model.layers[l_idx]
        for pname in proj_names:
            sub_a, sub_b = pname.split(".")
            mod = getattr(getattr(layer, sub_a), sub_b)
            w_deq = bnbF.dequantize_4bit(mod.weight.data, mod.weight.quant_state).float().cpu()
            W0_cache[f"model.layers.{l_idx}.{pname}"] = w_deq

    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    results = {}
    for cdir in ckpt_dirs:
        tname = os.path.basename(cdir)
        sf_path = os.path.join(cdir, "adapter_model.safetensors")
        cfg_path = os.path.join(cdir, "adapter_config.json")
        if not os.path.exists(sf_path) or not os.path.exists(cfg_path):
            continue
        with open(cfg_path, "r") as f:
            acfg = json.load(f)
        sd = load_safetensors(sf_path)
        r = int(acfg["r"])
        alpha = float(acfg["lora_alpha"])
        use_rslora = bool(acfg.get("use_rslora", False))
        use_dora = bool(acfg.get("use_dora", False))
        scaling = (alpha / math.sqrt(r)) if use_rslora else (alpha / r)

        eff_ranks, tail_ratios, mag_drifts, dir_shifts, frob_ratios = [], [], [], [], []
        top_spectra = []

        for key_base, W0 in W0_cache.items():
            pref = f"base_model.model.{key_base}"
            kA = f"{pref}.lora_A.weight"
            kB = f"{pref}.lora_B.weight"
            if kA not in sd or kB not in sd:
                continue
            A = sd[kA].float()
            B = sd[kB].float()
            dW = (B @ A) * scaling  # shape (out, in)

            # Effective rank of dW via fast QR-SVD (exact for rank <= r!)
            Q_B, R_B = torch.linalg.qr(B * scaling)
            Q_A, R_A = torch.linalg.qr(A.T)
            M = R_B @ R_A.T  # tiny r x r matrix!
            s = torch.linalg.svdvals(M).numpy()
            s = s[s > 1e-12]
            if len(s) > 0:
                p = s / np.sum(s)
                erank = float(np.exp(-np.sum(p * np.log(p + 1e-15))))
                tail_energy = float(np.sum(s[len(s) // 2:] ** 2) / (np.sum(s ** 2) + 1e-12))
                s_norm = (s / (s[0] + 1e-12)).tolist()
            else:
                erank, tail_energy, s_norm = 0.0, 0.0, []
            eff_ranks.append(erank)
            tail_ratios.append(tail_energy)
            top_spectra.append(s_norm)

            # Effective updated weight W_new
            V = W0 + dW
            if use_dora:
                kM = f"{pref}.lora_magnitude_vector"
                if kM in sd:
                    m_vec = sd[kM].float().view(-1, 1)
                else:
                    m_vec = torch.linalg.norm(W0, dim=1, keepdim=True)
                v_norm = torch.linalg.norm(V, dim=1, keepdim=True).clamp(min=1e-12)
                W_new = m_vec * (V / v_norm)
            else:
                W_new = V

            # Row/output-channel norm drift (DoRA normalizes each output row in nn.Linear [out, in])
            n0 = torch.linalg.norm(W0, dim=1).clamp(min=1e-12)
            n1 = torch.linalg.norm(W_new, dim=1).clamp(min=1e-12)
            rel_mag = float(torch.mean(torch.abs(n1 - n0) / n0).item())
            cos_sim = float(torch.mean(torch.sum(W0 * W_new, dim=1) / (n0 * n1)).item())
            frob = float((torch.linalg.norm(W_new - W0) / torch.linalg.norm(W0).clamp(min=1e-12)).item())

            mag_drifts.append(rel_mag)
            dir_shifts.append(1.0 - cos_sim)
            frob_ratios.append(frob)

        # Average normalized singular value spectrum across sampled matrices
        max_len = max((len(x) for x in top_spectra), default=0)
        mean_spec = []
        if max_len > 0:
            mat_s = np.zeros((len(top_spectra), max_len))
            for i, sp in enumerate(top_spectra):
                mat_s[i, :len(sp)] = sp
            mean_spec = mat_s.mean(axis=0).tolist()

        results[tname] = {
            "mode": "DoRA" if use_dora else ("rsLoRA" if use_rslora else "LoRA"),
            "rank": r,
            "alpha": alpha,
            "effective_scaling": scaling,
            "effective_rank_mean": float(np.mean(eff_ranks)) if eff_ranks else 0.0,
            "effective_rank_ratio": float(np.mean(eff_ranks) / r) if eff_ranks else 0.0,
            "high_freq_tail_energy_mean": float(np.mean(tail_ratios)) if tail_ratios else 0.0,
            "magnitude_rel_drift_mean": float(np.mean(mag_drifts)) if mag_drifts else 0.0,
            "directional_cosine_shift_mean": float(np.mean(dir_shifts)) if dir_shifts else 0.0,
            "frobenius_rel_update_mean": float(np.mean(frob_ratios)) if frob_ratios else 0.0,
            "mean_normalized_singular_values": mean_spec,
        }
        print(
            f"[SVD] {tname}: eRank={results[tname]['effective_rank_mean']:.2f}/{r} "
            f"MagDrift={results[tname]['magnitude_rel_drift_mean']:.5f} "
            f"DirShift={results[tname]['directional_cosine_shift_mean']:.6f}",
            flush=True,
        )

    out_path = os.path.join(RES_DIR, "wp4c_svd_spectral_analysis.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[SVD] Saved WP4C SVD spectral results -> {out_path}", flush=True)
    return results


# =============================================================================
# 3. WP7: Publication-Grade Vector Figures (Clean Layout, Zero Overlap)
# =============================================================================
def generate_publication_figures():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    palette = {"DoRA": "#D55E00", "LoRA": "#0072B2", "rsLoRA": "#009E73"}

    # --- Figure 2: DOE Distribution + Surrogate CV + Sobol Sensitivity ---
    doe_csv = os.path.join(RES_DIR, "wp2_doe_results.csv")
    cv_json = os.path.join(RES_DIR, "wp2_surrogate_cv_benchmark.json")
    sobol_json = os.path.join(RES_DIR, "wp2_sobol_sensitivity.json")
    if os.path.exists(doe_csv) and os.path.exists(cv_json) and os.path.exists(sobol_json):
        df_doe = pd.read_csv(doe_csv)
        with open(cv_json) as f:
            cv_data = json.load(f)
        with open(sobol_json) as f:
            sob = json.load(f)

        fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5), constrained_layout=True)

        # (a) Val Acc by PEFT Mode
        ax = axes[0, 0]
        sns.boxplot(data=df_doe, x="mode", y="val_acc_gen", hue="mode", order=["LoRA", "DoRA", "rsLoRA"], palette=palette, width=0.45, showfliers=False, legend=False, ax=ax)
        sns.stripplot(data=df_doe, x="mode", y="val_acc_gen", order=["LoRA", "DoRA", "rsLoRA"], color="#222222", alpha=0.65, size=4.5, jitter=0.15, ax=ax)
        ax.set_title("(a) Phase I Orthogonal LHS DOE Validation Accuracy")
        ax.set_xlabel("PEFT Method")
        ax.set_ylabel("Validation MCQ Accuracy (%)")

        # (b) Effective Step Scale vs Val Acc (revealing cliff!)
        ax = axes[0, 1]
        for mode in ["LoRA", "DoRA", "rsLoRA"]:
            sub = df_doe[df_doe["mode"] == mode]
            ax.scatter(np.log10(sub["effective_step_scale"]), sub["val_acc_gen"], label=mode, color=palette[mode], s=45, alpha=0.85, edgecolors="white", linewidth=0.5)
        ax.set_title("(b) Validation Accuracy vs. Effective Step Scale")
        ax.set_xlabel(r"$\log_{10}(\gamma \cdot \eta)$  (Effective Update Scale)")
        ax.set_ylabel("Validation MCQ Accuracy (%)")
        ax.legend(frameon=False, loc="lower left")

        # (c) 9 Surrogates Repeated 5-Fold CV Spearman & R2
        ax = axes[1, 0]
        names = sorted(cv_data.keys(), key=lambda k: cv_data[k]["cv_spearman_mean"])
        short_names = [n.replace("_", " ") for n in names]
        rhos = [cv_data[n]["cv_spearman_mean"] for n in names]
        rho_stds = [cv_data[n]["cv_spearman_std"] for n in names]
        y_pos = np.arange(len(names))
        ax.barh(y_pos, rhos, xerr=rho_stds, color="#4C72B0", alpha=0.88, capsize=3, height=0.62)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(short_names)
        ax.set_xlabel("5×5 Repeated CV Spearman Rank Correlation (ρ)")
        ax.set_title("(c) Offline Surrogate Predictive Ranking Quality")
        ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)

        # (d) Sobol Global Sensitivity (ST with 95% CI)
        ax = axes[1, 1]
        order_s = np.argsort(sob["ST"])
        s_names = [sob["names"][i] for i in order_s]
        st_vals = [sob["ST"][i] for i in order_s]
        st_ci = [sob["ST_conf"][i] for i in order_s]
        s1_vals = [sob["S1"][i] for i in order_s]
        yp = np.arange(len(s_names))
        ax.barh(yp + 0.16, st_vals, xerr=st_ci, height=0.3, color="#2C5F8A", label="Total Effect ($S_T$)", capsize=3)
        ax.barh(yp - 0.16, s1_vals, height=0.3, color="#8FBCE6", label="First-Order ($S_1$)")
        ax.set_yticks(yp)
        ax.set_yticklabels(s_names)
        ax.set_xlabel("Sobol Sensitivity Index (95% Bootstrap CI)")
        ax.set_title("(d) Global Hyperparameter Variance Decomposition")
        ax.legend(frameon=False, loc="lower right")

        fig.savefig(os.path.join(FIG_DIR, "fig2_doe_surrogate_cv_sobol.pdf"), dpi=300)
        fig.savefig(os.path.join(FIG_DIR, "fig2_doe_surrogate_cv_sobol.png"), dpi=300)
        plt.close(fig)

    # --- Figure 3: Anytime HPO Convergence + Multi-Seed Locked-Test Leaderboard ---
    hpo_csv = os.path.join(RES_DIR, "wp2_hpo_equal_budget_traces.csv")
    stats_json = os.path.join(RES_DIR, "wp3_statistical_tests_summary.json")
    if os.path.exists(hpo_csv) and os.path.exists(stats_json):
        df_hpo = pd.read_csv(hpo_csv)
        with open(stats_json) as f:
            st = json.load(f)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)

        ax = axes[0]
        opt_colors = {"Random_Search": "#7F7F7F", "Optuna_TPE": "#E69F00", "Standard_GP_EI": "#56B4E9", "SAEDE_EP": "#D55E00"}
        for opt_name, col in opt_colors.items():
            sub = df_hpo[df_hpo["optimizer"] == opt_name].sort_values("cum_gpu_hours")
            if len(sub):
                ax.step(sub["cum_gpu_hours"], sub["best_val_acc_so_far"], where="post", label=opt_name.replace("_", " "), color=col, linewidth=2.0)
        ax.set_xlabel("Cumulative Compute Cost (GPU-Hours)")
        ax.set_ylabel("Best Validation MCQ Accuracy (%)")
        ax.set_title("(a) Anytime HPO Convergence Under Equal Budget")
        ax.legend(frameon=False, loc="lower right")

        ax = axes[1]
        grps = list(st["groups"].keys())
        grps_sorted = sorted(grps, key=lambda g: st["groups"][g]["test_acc_mean"])
        means = [st["groups"][g]["test_acc_mean"] for g in grps_sorted]
        stds = [st["groups"][g]["test_acc_std"] for g in grps_sorted]
        labels = [g.replace("_", " ") for g in grps_sorted]
        yp = np.arange(len(grps_sorted))
        bars = ax.barh(yp, means, xerr=stds, color="#0072B2", alpha=0.88, capsize=4, height=0.58)
        zs_val = st["zero_shot_baseline"]["acc_pct"]
        ax.axvline(zs_val, color="#CC0000", linestyle="--", linewidth=1.4, label=f"Zero-Shot ({zs_val:.1f}%)")
        for i, (m, s) in enumerate(zip(means, stds)):
            ax.text(m + s + 0.3, i, f"{m:.1f}±{s:.1f}%", va="center", fontsize=8)
        ax.set_yticks(yp)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Locked ProteinLMBench Test Accuracy (%, 3-Seed Mean ± SD)")
        ax.set_title("(b) Final Untouched Test Set Verification")
        ax.set_xlim(left=max(35, min(means) - 5), right=max(means) + 7)
        ax.legend(frameon=False, loc="lower right")

        fig.savefig(os.path.join(FIG_DIR, "fig3_hpo_convergence_and_locked_test.pdf"), dpi=300)
        fig.savefig(os.path.join(FIG_DIR, "fig3_hpo_convergence_and_locked_test.png"), dpi=300)
        plt.close(fig)

    # --- Figure 4: Controlled Rank Sweep + Step-Size Matched Ablation + SVD Spectral Analysis ---
    wp4_dir = os.path.join(RES_DIR, "wp4_ablations")
    svd_json = os.path.join(RES_DIR, "wp4c_svd_spectral_analysis.json")
    if os.path.exists(wp4_dir):
        rank_recs, step_recs = [], []
        for jf in sorted(glob.glob(os.path.join(wp4_dir, "*.json"))):
            with open(jf) as f:
                r = json.load(f)
            if r.get("status") != "ok":
                continue
            if r["trial_name"].startswith("wp4a_rank_"):
                rank_recs.append(r)
            elif r["trial_name"].startswith("wp4b_step_"):
                step_recs.append(r)

        if rank_recs and step_recs:
            fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), constrained_layout=True)

            # (a) Controlled Rank Sweep
            ax = axes[0]
            for mode in ["LoRA", "DoRA", "rsLoRA"]:
                sub = sorted([x for x in rank_recs if x["mode"] == mode], key=lambda x: x["rank"])
                if sub:
                    ax.plot([x["rank"] for x in sub], [x["val_metrics"]["acc_gen"] for x in sub],
                            marker="o", linewidth=2.0, label=mode, color=palette[mode])
            ax.set_xscale("log", base=2)
            ax.set_xticks([4, 8, 16, 32, 64])
            ax.set_xticklabels(["4", "8", "16", "32", "64"])
            ax.set_xlabel("Adaptation Rank $r$ (Fixed $\\alpha=2r, \\eta=3\\times 10^{-5}, E=2$)")
            ax.set_ylabel("Validation MCQ Accuracy (%)")
            ax.set_title("(a) Controlled Rank-Scaling Sweep")
            ax.legend(frameon=False, loc="best")

            # (b) Effective Step-Size Matched 2x3 Ablation
            ax = axes[1]
            step_recs_sorted = sorted(step_recs, key=lambda x: x["trial_name"])
            x_lbls = [x["trial_name"].replace("wp4b_step_", "") for x in step_recs_sorted]
            y_vals = [x["val_metrics"]["acc_gen"] for x in step_recs_sorted]
            cols = [palette[x["mode"]] for x in step_recs_sorted]
            xp = np.arange(len(x_lbls))
            ax.bar(xp, y_vals, color=cols, alpha=0.88, width=0.6)
            for i, v in enumerate(y_vals):
                ax.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=7.5)
            ax.set_xticks(xp)
            ax.set_xticklabels(x_lbls, rotation=28, ha="right", fontsize=7.5)
            ax.set_ylabel("Validation MCQ Accuracy (%)")
            ax.set_title("(b) Step-Size Matched Ablation ($r=32$)")
            ax.set_ylim(0, max(y_vals) + 10)

            # (c) SVD Magnitude Drift vs Effective Rank (from WP4C)
            ax = axes[2]
            if os.path.exists(svd_json):
                with open(svd_json) as f:
                    svd = json.load(f)
                sub_keys = [k for k in sorted(svd.keys()) if "wp4b_step_" in k]
                if sub_keys:
                    x_s = [k.replace("wp4b_step_", "") for k in sub_keys]
                    mag_d = [svd[k]["magnitude_rel_drift_mean"] * 100.0 for k in sub_keys]
                    c_s = [palette[svd[k]["mode"]] for k in sub_keys]
                    xp2 = np.arange(len(x_s))
                    ax.bar(xp2, mag_d, color=c_s, alpha=0.88, width=0.6)
                    ax.set_xticks(xp2)
                    ax.set_xticklabels(x_s, rotation=28, ha="right", fontsize=7.5)
                    ax.set_ylabel("Mean Relative Column-Norm Drift (%)")
                    ax.set_title("(c) Weight-Matrix Norm Distortion ($\\Delta W$)")
            fig.savefig(os.path.join(FIG_DIR, "fig4_controlled_ablations_and_svd.pdf"), dpi=300)
            fig.savefig(os.path.join(FIG_DIR, "fig4_controlled_ablations_and_svd.png"), dpi=300)
            plt.close(fig)

    print(f"[Figures] Saved publication figures in {FIG_DIR}", flush=True)


def run_wp5_qwen3_stats():
    wp5_dir = os.path.join(RES_DIR, "wp5_qwen3_cross_arch")
    p0_dir = os.path.join(RES_DIR, "phase0_baselines")
    zs_pred_path = os.path.join(p0_dir, "preds", "zero_shot_qwen3_locked_test.json")
    if not os.path.exists(zs_pred_path) or not os.path.exists(wp5_dir):
        print("[Stats] WP5 Qwen3 results not ready yet; skipping.", flush=True)
        return None
    zs_vec = load_per_q_correct(zs_pred_path)
    zs_acc, zs_lo, zs_hi = bootstrap_acc_ci(zs_vec)
    groups = {}
    for jf in sorted(glob.glob(os.path.join(wp5_dir, "*.json"))):
        with open(jf, "r", encoding="utf-8") as f:
            rec = json.load(f)
        if rec.get("status") != "ok" or rec.get("test_metrics") is None:
            continue
        tname = rec["trial_name"]
        grp = tname.rsplit("_seed", 1)[0]
        pfile = os.path.join(wp5_dir, "preds", f"{tname}_locked_test.json")
        if not os.path.exists(pfile):
            continue
        rec["_test_vec"] = load_per_q_correct(pfile)
        groups.setdefault(grp, []).append(rec)

    out = {
        "zero_shot_qwen3": {"acc_pct": zs_acc, "ci95": [zs_lo, zs_hi], "correct": int(zs_vec.sum()), "total": int(len(zs_vec))},
        "groups": {},
    }
    for grp, recs in groups.items():
        accs = [r["test_metrics"]["acc_gen"] for r in recs]
        vecs = np.vstack([r["_test_vec"] for r in recs])
        maj_vec = (vecs.mean(axis=0) >= 0.5).astype(int)
        out["groups"][grp] = {
            "n_seeds": len(recs),
            "mode": recs[0]["mode"],
            "rank": recs[0]["rank"],
            "trainable_params": recs[0]["trainable_params"],
            "test_acc_mean": float(np.mean(accs)),
            "test_acc_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
            "val_acc_mean": float(np.mean([r["val_metrics"]["acc_gen"] for r in recs])),
            "vs_zero_shot_majority": exact_mcnemar_and_paired_boot(maj_vec, zs_vec),
        }
    out_path = os.path.join(RES_DIR, "wp5_qwen3_stats_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Stats] Saved WP5 Qwen3 statistical summary -> {out_path}", flush=True)
    return out


def export_gpu_hours_ledger():
    """Transparent per-phase GPU-hour accounting across every single completed trial (R4.6 / SA.4)."""
    ledger = {"by_phase": {}, "total_runs": 0, "total_train_gpu_hours": 0.0, "total_eval_gpu_hours": 0.0, "total_wall_gpu_hours": 0.0}
    for jf in sorted(glob.glob(os.path.join(RES_DIR, "*", "*.json"))):
        if "preds" in jf or "locked_final_configs" in jf:
            continue
        try:
            with open(jf, "r", encoding="utf-8") as f:
                r = json.load(f)
            if r.get("status") != "ok":
                continue
        except Exception:
            continue
        ph = os.path.basename(os.path.dirname(jf))
        entry = ledger["by_phase"].setdefault(ph, {"runs": 0, "train_gpu_hours": 0.0, "eval_gpu_hours": 0.0, "total_gpu_hours": 0.0})
        th = float(r.get("train_time_sec", 0.0)) / 3600.0
        eh = float(r.get("eval_time_sec", 0.0)) / 3600.0
        wh = float(r.get("total_time_sec", th * 3600 + eh * 3600)) / 3600.0
        entry["runs"] += 1
        entry["train_gpu_hours"] += th
        entry["eval_gpu_hours"] += eh
        entry["total_gpu_hours"] += wh
        ledger["total_runs"] += 1
        ledger["total_train_gpu_hours"] += th
        ledger["total_eval_gpu_hours"] += eh
        ledger["total_wall_gpu_hours"] += wh

    out_path = os.path.join(RES_DIR, "gpu_hours_ledger.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)
    print(f"[Ledger] Saved transparent GPU-hours ledger ({ledger['total_runs']} runs, {ledger['total_wall_gpu_hours']:.2f} GPUh) -> {out_path}", flush=True)
    return ledger


if __name__ == "__main__":
    run_wp3_statistical_suite()
    run_wp5_qwen3_stats()
    run_wp4c_svd_analysis(device="cuda:0")
    export_gpu_hours_ledger()
    generate_publication_figures()
