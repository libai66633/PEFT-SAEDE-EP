import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
import json
import math
import warnings
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(4)
import torch.nn as nn
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from scipy.stats import norm, spearmanr, qmc
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor,
    HistGradientBoostingRegressor,
    StackingRegressor,
)
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import RidgeCV
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern, WhiteKernel, RBF
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error

from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol

warnings.filterwarnings("ignore")

# =============================================================================
# Search Space Definition (Mixed Discrete-Continuous Hybrid Space)
# =============================================================================
RANKS = [4, 8, 16, 32, 64]
ALPHAS = [8.0, 16.0, 32.0, 64.0, 128.0]
MODES = ["LoRA", "rsLoRA", "DoRA"]
EPOCHS_LIST = [1, 2, 3]
LR_MIN, LR_MAX = 1.0e-5, 1.5e-4
GN_MIN, GN_MAX = 0.3, 1.0

# Continuous latent representation for SAEDE-EP / BO / Sobol:
# z = [log2(r) in [2,6], log2(alpha) in [3,7], mode_idx in [0,2], log10(lr) in [-5.0, -3.8239], epochs in [1,3], gn in [0.3, 1.0]]
Z_BOUNDS = np.array([
    [2.0, 6.0],
    [3.0, 7.0],
    [0.0, 2.0],
    [math.log10(LR_MIN), math.log10(LR_MAX)],
    [1.0, 3.0],
    [GN_MIN, GN_MAX],
], dtype=float)

# Exact trainable parameter count for BioMistral-7B (32 layers, 7 linear projections)
# LoRA/rsLoRA: 2,621,440 * r ; DoRA adds 32 * 43,008 = 1,376,256 magnitude params
def exact_trainable_params_biomistral(mode: str, rank: int) -> int:
    base = 2_621_440 * int(rank)
    return base + (1_376_256 if mode == "DoRA" else 0)


def decode_z(z: np.ndarray) -> dict:
    r = int(2 ** int(np.clip(np.round(z[0]), 2, 6)))
    alpha = float(2 ** int(np.clip(np.round(z[1]), 3, 7)))
    mode = MODES[int(np.clip(np.round(z[2]), 0, 2))]
    lr = float(10.0 ** float(np.clip(z[3], Z_BOUNDS[3, 0], Z_BOUNDS[3, 1])))
    epochs = int(np.clip(np.round(z[4]), 1, 3))
    gn = round(float(np.clip(z[5], GN_MIN, GN_MAX)), 3)
    return {
        "mode": mode,
        "rank": r,
        "alpha": alpha,
        "lr": lr,
        "epochs": epochs,
        "max_grad_norm": gn,
    }


def encode_cfg_to_z(cfg: dict) -> np.ndarray:
    return np.array([
        math.log2(cfg["rank"]),
        math.log2(cfg["alpha"]),
        float(MODES.index(cfg["mode"])),
        math.log10(cfg["lr"]),
        float(cfg["epochs"]),
        float(cfg["max_grad_norm"]),
    ], dtype=float)


def cfg_signature(cfg: dict) -> tuple:
    return (
        cfg["mode"],
        int(cfg["rank"]),
        int(round(cfg["alpha"])),
        round(math.log10(cfg["lr"]), 2),
        int(cfg["epochs"]),
        round(float(cfg["max_grad_norm"]), 1),
    )


def generate_orthogonal_lhs_doe(n_samples: int = 36, seed: int = 2026) -> list:
    """True space-filling orthogonal Latin Hypercube Sampling stratified evenly across {LoRA, rsLoRA, DoRA}."""
    assert n_samples % 3 == 0, "n_samples must be divisible by 3 for exact mode stratification"
    per_mode = n_samples // 3
    configs = []
    for m_idx, mode in enumerate(MODES):
        sampler = qmc.LatinHypercube(d=5, optimization="random-cd", seed=seed + m_idx * 101)
        u = sampler.random(n=per_mode)  # shape (per_mode, 5) in [0, 1]
        for row in u:
            r = RANKS[min(len(RANKS) - 1, int(row[0] * len(RANKS)))]
            alpha = ALPHAS[min(len(ALPHAS) - 1, int(row[1] * len(ALPHAS)))]
            log_lr = Z_BOUNDS[3, 0] + row[2] * (Z_BOUNDS[3, 1] - Z_BOUNDS[3, 0])
            lr = float(10.0 ** log_lr)
            epochs = EPOCHS_LIST[min(len(EPOCHS_LIST) - 1, int(row[3] * len(EPOCHS_LIST)))]
            gn = round(GN_MIN + row[4] * (GN_MAX - GN_MIN), 3)
            configs.append({
                "mode": mode,
                "rank": int(r),
                "alpha": float(alpha),
                "lr": lr,
                "epochs": int(epochs),
                "max_grad_norm": gn,
            })
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(configs))
    return [configs[i] for i in order]


def build_feature_matrix(cfgs) -> np.ndarray:
    """Rich physical feature vector for surrogate regression."""
    rows = []
    for c in cfgs:
        r = float(c["rank"])
        a = float(c["alpha"])
        mode = c["mode"]
        lr = float(c["lr"])
        ep = float(c["epochs"])
        gn = float(c["max_grad_norm"])
        is_lora = 1.0 if mode == "LoRA" else 0.0
        is_rslora = 1.0 if mode == "rsLoRA" else 0.0
        is_dora = 1.0 if mode == "DoRA" else 0.0
        eff_scale = (a / math.sqrt(r)) if mode == "rsLoRA" else (a / r)
        rows.append([
            math.log2(r),
            math.log2(a),
            math.log2(a / r),
            math.log2(eff_scale),
            math.log10(lr),
            math.log10(eff_scale * lr),
            ep,
            gn,
            is_lora,
            is_rslora,
            is_dora,
        ])
    return np.asarray(rows, dtype=float)


# =============================================================================
# 9 Competing Surrogate Modeling Paradigms (Explicitly including TuRBO!)
# =============================================================================
class PureTreeEnsembleSurrogate:
    name = "Pure_Tree_Ensemble"
    def __init__(self, seed=42):
        self.et = ExtraTreesRegressor(n_estimators=200, max_depth=8, min_samples_leaf=2, random_state=seed)
        self.rf = RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=2, random_state=seed + 1)
    def fit(self, X, y):
        self.et.fit(X, y)
        self.rf.fit(X, y)
        return self
    def predict(self, X, return_std=False):
        p1 = self.et.predict(X)
        p2 = self.rf.predict(X)
        mu = 0.5 * (p1 + p2)
        if not return_std:
            return mu
        # Tree-level dispersion across ensemble
        all_t = np.vstack([t.predict(X) for t in self.et.estimators_[:50]] + [t.predict(X) for t in self.rf.estimators_[:50]])
        return mu, np.std(all_t, axis=0)


class BoundedTanhANNSurrogate:
    name = "Bounded_Tanh_ANN"
    def __init__(self, seed=42):
        self.scaler = StandardScaler()
        self.mlp = MLPRegressor(hidden_layer_sizes=(64, 32), activation="tanh", solver="lbfgs", alpha=0.5, max_iter=1500, random_state=seed)
        self.ymin, self.ymax = 0.0, 100.0
    def fit(self, X, y):
        self.ymin = max(0.0, float(np.min(y)) - 5.0)
        self.ymax = min(100.0, float(np.max(y)) + 5.0)
        span = max(1.0, self.ymax - self.ymin)
        y_scaled = np.clip((y - self.ymin) / span, 0.02, 0.98)
        y_atanh = np.arctanh(2.0 * y_scaled - 1.0)
        Xs = self.scaler.fit_transform(X)
        self.mlp.fit(Xs, y_atanh)
        return self
    def predict(self, X, return_std=False):
        Xs = self.scaler.transform(X)
        raw = self.mlp.predict(Xs)
        mu = self.ymin + (self.ymax - self.ymin) * 0.5 * (1.0 + np.tanh(raw))
        return (mu, np.full_like(mu, 1.5)) if return_std else mu


class BayesianGPEISurrogate:
    name = "Bayesian_GP_EI"
    def __init__(self, seed=42):
        self.scaler = StandardScaler()
        kernel = C(10.0, (1e-2, 1e3)) * Matern(length_scale=1.5, length_scale_bounds=(0.1, 20.0), nu=2.5) + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-3, 50.0))
        self.gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=3, normalize_y=True, random_state=seed)
        self.y_best = 50.0
    def fit(self, X, y):
        self.y_best = float(np.max(y))
        Xs = self.scaler.fit_transform(X)
        self.gp.fit(Xs, y)
        return self
    def predict(self, X, return_std=False):
        Xs = self.scaler.transform(X)
        return self.gp.predict(Xs, return_std=return_std)
    def acquisition_ei(self, X, xi=0.01):
        mu, sigma = self.predict(X, return_std=True)
        sigma = np.maximum(sigma, 1e-9)
        imp = mu - self.y_best - xi
        Z = imp / sigma
        return imp * norm.cdf(Z) + sigma * norm.pdf(Z)


class DeepManifoldKernelSurrogate:
    name = "Deep_Manifold_Kernel_DKL"
    def __init__(self, seed=42):
        self.seed = seed
        self.scaler = StandardScaler()
        self.net = None
        self.gp = None
    def fit(self, X, y):
        torch.manual_seed(self.seed)
        Xs = self.scaler.fit_transform(X)
        d_in = Xs.shape[1]
        net = nn.Sequential(
            nn.Linear(d_in, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
        )
        head = nn.Linear(16, 1)
        opt = torch.optim.AdamW(list(net.parameters()) + list(head.parameters()), lr=1e-2, weight_decay=1e-2)
        xt = torch.tensor(Xs, dtype=torch.float32)
        yt = torch.tensor((y - np.mean(y)) / (np.std(y) + 1e-6), dtype=torch.float32).unsqueeze(1)
        net.train()
        for _ in range(250):
            opt.zero_grad()
            pred = head(net(xt))
            loss = nn.functional.mse_loss(pred, yt)
            loss.backward()
            opt.step()
        net.eval()
        self.net = net
        with torch.no_grad():
            emb = self.net(xt).numpy()
        kernel = C(10.0) * RBF(length_scale=1.5) + WhiteKernel(noise_level=1.0)
        self.gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2, normalize_y=True, random_state=self.seed)
        self.gp.fit(emb, y)
        return self
    def predict(self, X, return_std=False):
        Xs = self.scaler.transform(X)
        with torch.no_grad():
            emb = self.net(torch.tensor(Xs, dtype=torch.float32)).numpy()
        return self.gp.predict(emb, return_std=return_std)


class StackingMetaLearnerSurrogate:
    name = "Stacking_MetaLearner"
    def __init__(self, seed=42):
        self.model = StackingRegressor(
            estimators=[
                ("et", ExtraTreesRegressor(n_estimators=150, max_depth=8, random_state=seed)),
                ("rf", RandomForestRegressor(n_estimators=150, max_depth=8, random_state=seed + 1)),
                ("hgb", HistGradientBoostingRegressor(max_depth=4, max_iter=100, min_samples_leaf=5, random_state=seed + 2)),
            ],
            final_estimator=RidgeCV(alphas=np.logspace(-2, 3, 20)),
            cv=5,
        )
    def fit(self, X, y):
        self.model.fit(X, y)
        return self
    def predict(self, X, return_std=False):
        mu = self.model.predict(X)
        if not return_std:
            return mu
        preds = np.vstack([est.predict(X) for est in self.model.estimators_])
        return mu, np.std(preds, axis=0)


class SecondOrderHessianRSMSurrogate:
    name = "SecondOrder_Hessian_RSM"
    def __init__(self, seed=42):
        self.pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("ridge", RidgeCV(alphas=np.logspace(-1, 4, 30))),
        ])
    def fit(self, X, y):
        self.pipe.fit(X, y)
        return self
    def predict(self, X, return_std=False):
        mu = np.clip(self.pipe.predict(X), 0.0, 100.0)
        return (mu, np.full_like(mu, 2.0)) if return_std else mu


class PessimisticLCBEnsembleSurrogate:
    name = "Pessimistic_LCB"
    def __init__(self, kappa=1.5, seed=42):
        self.kappa = kappa
        self.m_tree = PureTreeEnsembleSurrogate(seed=seed)
        self.m_gp = BayesianGPEISurrogate(seed=seed + 10)
        self.m_stack = StackingMetaLearnerSurrogate(seed=seed + 20)
        self.m_ann = BoundedTanhANNSurrogate(seed=seed + 30)
    def fit(self, X, y):
        self.m_tree.fit(X, y)
        self.m_gp.fit(X, y)
        self.m_stack.fit(X, y)
        self.m_ann.fit(X, y)
        return self
    def predict(self, X, return_std=False):
        p1, s1 = self.m_tree.predict(X, return_std=True)
        p2, s2 = self.m_gp.predict(X, return_std=True)
        p3 = self.m_stack.predict(X)
        p4 = self.m_ann.predict(X)
        mat = np.vstack([p1, p2, p3, p4])
        mu = np.mean(mat, axis=0)
        epistemic = np.sqrt(np.var(mat, axis=0) + 0.25 * (s1**2 + s2**2))
        return (mu, epistemic) if return_std else mu
    def acquisition_lcb(self, X):
        mu, sig = self.predict(X, return_std=True)
        return mu - self.kappa * sig


class ParetoMultiObjectiveSurrogate:
    name = "Pareto_MultiObjective"
    def __init__(self, penalty_weight=2.0, seed=42):
        self.penalty_weight = penalty_weight
        self.base = PessimisticLCBEnsembleSurrogate(kappa=1.0, seed=seed)
    def fit(self, X, y):
        self.base.fit(X, y)
        return self
    def predict(self, X, return_std=False):
        return self.base.predict(X, return_std=return_std)
    def acquisition_pareto(self, cfgs):
        X = build_feature_matrix(cfgs)
        mu, sig = self.base.predict(X, return_std=True)
        lcb = mu - 1.0 * sig
        # Parameter sparsity objective: log10(trainable_params / 1e7) + compute time proxy (DoRA 3x, epochs linear)
        penalties = []
        for c in cfgs:
            n_p = exact_trainable_params_biomistral(c["mode"], c["rank"])
            p_term = math.log10(n_p / 1e7)  # 0.02 for LoRA r=4, 0.93 for DoRA r=32
            t_term = (0.8 if c["mode"] == "DoRA" else 0.0) + 0.3 * (c["epochs"] - 1)
            penalties.append(self.penalty_weight * p_term + t_term)
        return lcb - np.asarray(penalties), mu, sig


class TuRBOTrustRegionSurrogate:
    name = "TuRBO_TrustRegion"
    def __init__(self, tr_length=0.5, seed=42):
        self.tr_length = tr_length
        self.seed = seed
        self.gp = BayesianGPEISurrogate(seed=seed)
        self.x_center = None
        self.z_center = None
    def fit(self, X, y, cfgs=None):
        self.gp.fit(X, y)
        best_i = int(np.argmax(y))
        self.x_center = X[best_i].copy()
        if cfgs is not None:
            self.z_center = encode_cfg_to_z(cfgs[best_i])
        return self
    def predict(self, X, return_std=False):
        return self.gp.predict(X, return_std=return_std)
    def sample_trust_region_candidates(self, n=1000, seed=None):
        rng = np.random.default_rng(self.seed if seed is None else seed)
        spans = (Z_BOUNDS[:, 1] - Z_BOUNDS[:, 0]) * self.tr_length
        lo = np.maximum(Z_BOUNDS[:, 0], self.z_center - 0.5 * spans)
        hi = np.minimum(Z_BOUNDS[:, 1], self.z_center + 0.5 * spans)
        Z = rng.uniform(lo, hi, size=(n, len(Z_BOUNDS)))
        cfgs = [decode_z(z) for z in Z]
        X = build_feature_matrix(cfgs)
        mu, sig = self.gp.predict(X, return_std=True)
        # Thompson-like posterior sample + mild pessimism
        samples = mu + rng.normal(0.0, 1.0, size=len(mu)) * np.minimum(sig, 2.0)
        return cfgs, samples, mu, sig


ALL_SURROGATE_BUILDERS = [
    ("Pure_Tree_Ensemble", lambda s: PureTreeEnsembleSurrogate(seed=s)),
    ("Pessimistic_LCB", lambda s: PessimisticLCBEnsembleSurrogate(kappa=1.5, seed=s)),
    ("Bayesian_GP_EI", lambda s: BayesianGPEISurrogate(seed=s)),
    ("Pareto_MultiObjective", lambda s: ParetoMultiObjectiveSurrogate(seed=s)),
    ("Bounded_Tanh_ANN", lambda s: BoundedTanhANNSurrogate(seed=s)),
    ("Deep_Manifold_Kernel_DKL", lambda s: DeepManifoldKernelSurrogate(seed=s)),
    ("Stacking_MetaLearner", lambda s: StackingMetaLearnerSurrogate(seed=s)),
    ("SecondOrder_Hessian_RSM", lambda s: SecondOrderHessianRSMSurrogate(seed=s)),
    ("TuRBO_TrustRegion", lambda s: TuRBOTrustRegionSurrogate(seed=s)),
]


# =============================================================================
# Offline 5x5 Repeated Cross-Validation Benchmark across ALL 9 Surrogates
# =============================================================================
def benchmark_surrogates_cv(cfgs: list, y: np.ndarray, out_json: str, out_oof_csv: str, seed: int = 2026):
    X = build_feature_matrix(cfgs)
    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=seed)
    summary = {}
    oof_records = []

    for name, builder in ALL_SURROGATE_BUILDERS:
        r2s, rmses, maes, rhos, top10_recalls = [], [], [], [], []
        oof_sum = np.zeros(len(y), dtype=float)
        oof_cnt = np.zeros(len(y), dtype=float)

        for split_i, (tr_idx, va_idx) in enumerate(rkf.split(X)):
            model = builder(seed + split_i)
            model.fit(X[tr_idx], y[tr_idx])
            pred = model.predict(X[va_idx])
            oof_sum[va_idx] += pred
            oof_cnt[va_idx] += 1.0

            y_va = y[va_idx]
            r2s.append(float(r2_score(y_va, pred)))
            rmses.append(float(root_mean_squared_error(y_va, pred)))
            maes.append(float(mean_absolute_error(y_va, pred)))
            rho = spearmanr(y_va, pred).statistic
            rhos.append(float(rho) if np.isfinite(rho) else 0.0)

            k = max(1, int(math.ceil(0.2 * len(y_va))))
            true_top = set(np.argsort(y_va)[-k:])
            pred_top = set(np.argsort(pred)[-k:])
            top10_recalls.append(len(true_top & pred_top) / k)

        oof_mean = oof_sum / np.maximum(1.0, oof_cnt)
        oof_r2 = float(r2_score(y, oof_mean))
        oof_rmse = float(root_mean_squared_error(y, oof_mean))
        oof_rho = float(spearmanr(y, oof_mean).statistic)

        summary[name] = {
            "cv_r2_mean": float(np.mean(r2s)),
            "cv_r2_std": float(np.std(r2s)),
            "cv_rmse_mean": float(np.mean(rmses)),
            "cv_rmse_std": float(np.std(rmses)),
            "cv_mae_mean": float(np.mean(maes)),
            "cv_mae_std": float(np.std(maes)),
            "cv_spearman_mean": float(np.mean(rhos)),
            "cv_spearman_std": float(np.std(rhos)),
            "cv_top20pct_recall_mean": float(np.mean(top10_recalls)),
            "oof_pooled_r2": oof_r2,
            "oof_pooled_rmse": oof_rmse,
            "oof_pooled_spearman": oof_rho,
        }
        for i in range(len(y)):
            oof_records.append({
                "surrogate": name,
                "sample_idx": i,
                "mode": cfgs[i]["mode"],
                "rank": cfgs[i]["rank"],
                "observed_val_acc": float(y[i]),
                "oof_pred_val_acc": float(oof_mean[i]),
            })

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame(oof_records).to_csv(out_oof_csv, index=False)
    return summary


# =============================================================================
# Sobol Global Variance Decomposition + Permutation Importance (WP2 / R2.14 / R3.9)
# =============================================================================
def compute_sobol_sensitivity(cfgs: list, y: np.ndarray, out_json: str, seed: int = 2026):
    X = build_feature_matrix(cfgs)
    surrogate = PessimisticLCBEnsembleSurrogate(kappa=1.5, seed=seed).fit(X, y)

    problem = {
        "num_vars": 6,
        "names": ["Rank (r)", "Alpha (α)", "PEFT Mode", "Learning Rate (η)", "Epochs (E)", "Grad Clip"],
        "bounds": Z_BOUNDS.tolist(),
    }
    param_values = sobol_sample.sample(problem, 1024, calc_second_order=False, seed=seed)
    sample_cfgs = [decode_z(z) for z in param_values]
    X_s = build_feature_matrix(sample_cfgs)
    Y_s = surrogate.predict(X_s)

    Si = sobol.analyze(problem, Y_s, calc_second_order=False, num_resamples=1000, conf_level=0.95, seed=seed)

    # Cross-check with Tree Permutation Importance on raw 6D encoded matrix
    Z_raw = np.vstack([encode_cfg_to_z(c) for c in cfgs])
    rf = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=seed).fit(Z_raw, y)
    perm = permutation_importance(rf, Z_raw, y, n_repeats=50, random_state=seed)

    out = {
        "method": "Saltelli-Sobol variance-based global sensitivity analysis (N=1024, 1000 bootstrap resamples, 95% CI) on Pessimistic LCB Ensemble surrogate, cross-checked via RF permutation importance",
        "names": problem["names"],
        "S1": [float(x) for x in Si["S1"]],
        "S1_conf": [float(x) for x in Si["S1_conf"]],
        "ST": [float(x) for x in Si["ST"]],
        "ST_conf": [float(x) for x in Si["ST_conf"]],
        "ST_normalized_pct": [float(100.0 * max(0.0, x) / max(1e-9, sum(max(0.0, v) for v in Si["ST"]))) for x in Si["ST"]],
        "perm_importance_mean": [float(x) for x in perm.importances_mean],
        "perm_importance_std": [float(x) for x in perm.importances_std],
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


# =============================================================================
# Fixed, Rigorous SAEDE-EP Evolutionary Optimizer (DE/rand/1, DE/best/2, DE/current-to-best/1 + EP perturbation)
# =============================================================================
class SAEDE_EP:
    """
    Self-Adaptive Ensemble Differential Evolution with Evolutionary Programming Perturbation.
    Explicitly tracks per-individual F_i, CR_i, and strategy_i with Lehmer-mean adaptation
    and stagnation-triggered Gaussian/random population perturbation.
    """
    def __init__(self, objective_fn, pop_size=60, max_gen=120, stagnation_thresh=25, perturb_rate=0.3, seed=42):
        self.objective_fn = objective_fn
        self.pop_size = pop_size
        self.max_gen = max_gen
        self.stagnation_thresh = stagnation_thresh
        self.perturb_rate = perturb_rate
        self.rng = np.random.default_rng(seed)
        self.dim = len(Z_BOUNDS)

    def _eval_pop(self, pop_z):
        cfgs = [decode_z(z) for z in pop_z]
        return self.objective_fn(cfgs)

    def run(self):
        # LHS-initialized population
        lhs = qmc.LatinHypercube(d=self.dim, seed=int(self.rng.integers(0, 10**6))).random(n=self.pop_size)
        pop = Z_BOUNDS[:, 0] + lhs * (Z_BOUNDS[:, 1] - Z_BOUNDS[:, 0])
        fitness = self._eval_pop(pop)

        strategy_probs = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])
        mu_F, mu_CR = 0.5, 0.7
        best_idx = int(np.argmax(fitness))
        best_fit = float(fitness[best_idx])
        best_ind = pop[best_idx].copy()

        history = [best_fit]
        stagnation = 0

        for _ in range(self.max_gen):
            prev_best = best_fit
            offspring = np.zeros_like(pop)
            F_vec = np.zeros(self.pop_size)
            CR_vec = np.zeros(self.pop_size)
            strat_vec = np.zeros(self.pop_size, dtype=int)

            for i in range(self.pop_size):
                F_i = float(np.clip(self.rng.standard_cauchy() * 0.1 + mu_F, 0.1, 1.0))
                CR_i = float(np.clip(self.rng.normal(mu_CR, 0.1), 0.05, 1.0))
                strat_i = int(self.rng.choice([0, 1, 2], p=strategy_probs))
                F_vec[i], CR_vec[i], strat_vec[i] = F_i, CR_i, strat_i

                pool = [k for k in range(self.pop_size) if k != i]
                r = self.rng.choice(pool, size=4, replace=False)

                if strat_i == 0:  # DE/rand/1
                    v = pop[r[0]] + F_i * (pop[r[1]] - pop[r[2]])
                elif strat_i == 1:  # DE/best/2
                    v = best_ind + F_i * (pop[r[0]] - pop[r[1]]) + F_i * (pop[r[2]] - pop[r[3]])
                else:  # DE/current-to-best/1
                    v = pop[i] + F_i * (best_ind - pop[i]) + F_i * (pop[r[0]] - pop[r[1]])

                j_rand = int(self.rng.integers(0, self.dim))
                u = pop[i].copy()
                for j in range(self.dim):
                    if self.rng.uniform() < CR_i or j == j_rand:
                        u[j] = np.clip(v[j], Z_BOUNDS[j, 0], Z_BOUNDS[j, 1])
                offspring[i] = u

            off_fit = self._eval_pop(offspring)
            succ_F, succ_CR = [], []
            strat_succ = np.zeros(3)
            strat_att = np.zeros(3)

            for i in range(self.pop_size):
                s_i = strat_vec[i]
                strat_att[s_i] += 1.0
                if off_fit[i] > fitness[i]:
                    pop[i] = offspring[i]
                    fitness[i] = off_fit[i]
                    succ_F.append(F_vec[i])
                    succ_CR.append(CR_vec[i])
                    strat_succ[s_i] += 1.0
                    if fitness[i] > best_fit:
                        best_fit = float(fitness[i])
                        best_ind = pop[i].copy()

            if succ_F:
                sf = np.asarray(succ_F)
                mu_F = 0.9 * mu_F + 0.1 * float(np.sum(sf ** 2) / np.sum(sf))
            if succ_CR:
                mu_CR = 0.9 * mu_CR + 0.1 * float(np.mean(succ_CR))

            rates = (strat_succ + 0.05) / (strat_att + 0.15)
            strategy_probs = 0.8 * strategy_probs + 0.2 * (rates / np.sum(rates))
            strategy_probs = np.clip(strategy_probs, 0.1, 0.8)
            strategy_probs /= np.sum(strategy_probs)

            if best_fit > prev_best + 1e-4:
                stagnation = 0
            else:
                stagnation += 1

            # EP-style stagnation perturbation (Gaussian mutation around elite + random exploration)
            if stagnation >= self.stagnation_thresh:
                n_rep = max(1, int(self.pop_size * self.perturb_rate))
                worst_idx = np.argsort(fitness)[:n_rep]
                spans = Z_BOUNDS[:, 1] - Z_BOUNDS[:, 0]
                for k, wi in enumerate(worst_idx):
                    if k < n_rep // 2:
                        pop[wi] = np.clip(best_ind + self.rng.normal(0.0, 0.15, size=self.dim) * spans, Z_BOUNDS[:, 0], Z_BOUNDS[:, 1])
                    else:
                        pop[wi] = self.rng.uniform(Z_BOUNDS[:, 0], Z_BOUNDS[:, 1])
                fitness[worst_idx] = self._eval_pop(pop[worst_idx])
                stagnation = 0

            history.append(best_fit)

        # Return sorted unique elite population
        order = np.argsort(fitness)[::-1]
        elites = []
        seen = set()
        for idx in order:
            cfg = decode_z(pop[idx])
            sig = cfg_signature(cfg)
            if sig not in seen:
                seen.add(sig)
                elites.append((cfg, float(fitness[idx])))
        return {
            "best_config": decode_z(best_ind),
            "best_fitness": best_fit,
            "elites": elites,
            "convergence": history,
        }


# =============================================================================
# Equal-Budget Batch Proposers for Phase III HPO Comparison
# =============================================================================
def propose_random_batch(n: int, existing_sigs: set, seed: int) -> list:
    rng = np.random.default_rng(seed)
    out = []
    attempts = 0
    while len(out) < n and attempts < 5000:
        attempts += 1
        z = rng.uniform(Z_BOUNDS[:, 0], Z_BOUNDS[:, 1])
        cfg = decode_z(z)
        sig = cfg_signature(cfg)
        if sig not in existing_sigs:
            existing_sigs.add(sig)
            out.append({"cfg": cfg, "pred_mu": None, "pred_std": None, "tag": "random"})
    return out


def propose_optuna_tpe_batch(n: int, history_cfgs: list, history_y: np.ndarray, existing_sigs: set, seed: int) -> list:
    sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True, n_startup_trials=10)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    distributions = {
        "mode": optuna.distributions.CategoricalDistribution(MODES),
        "rank": optuna.distributions.CategoricalDistribution(RANKS),
        "alpha": optuna.distributions.CategoricalDistribution(ALPHAS),
        "lr": optuna.distributions.FloatDistribution(LR_MIN, LR_MAX, log=True),
        "epochs": optuna.distributions.CategoricalDistribution(EPOCHS_LIST),
        "max_grad_norm": optuna.distributions.FloatDistribution(GN_MIN, GN_MAX),
    }
    for cfg, val in zip(history_cfgs, history_y):
        trial = optuna.trial.create_trial(
            params={
                "mode": cfg["mode"],
                "rank": int(cfg["rank"]),
                "alpha": float(cfg["alpha"]),
                "lr": float(np.clip(cfg["lr"], LR_MIN, LR_MAX)),
                "epochs": int(cfg["epochs"]),
                "max_grad_norm": float(np.clip(cfg["max_grad_norm"], GN_MIN, GN_MAX)),
            },
            distributions=distributions,
            value=float(val),
        )
        study.add_trial(trial)

    out = []
    for k in range(n):
        for _ in range(100):
            t = study.ask(distributions)
            cfg = {
                "mode": t.params["mode"],
                "rank": int(t.params["rank"]),
                "alpha": float(t.params["alpha"]),
                "lr": float(t.params["lr"]),
                "epochs": int(t.params["epochs"]),
                "max_grad_norm": round(float(t.params["max_grad_norm"]), 3),
            }
            sig = cfg_signature(cfg)
            if sig not in existing_sigs:
                existing_sigs.add(sig)
                out.append({"cfg": cfg, "pred_mu": None, "pred_std": None, "tag": "optuna_tpe"})
                # Tell median hallucinated value so subsequent batch points diversify cleanly
                study.tell(t, float(np.median(history_y)))
                break
    return out


def propose_gp_ei_batch(n: int, history_cfgs: list, history_y: np.ndarray, existing_sigs: set, seed: int) -> list:
    """Standard GP-EI with Kriging Believer batch hallucination."""
    X_cur = build_feature_matrix(history_cfgs)
    y_cur = np.asarray(history_y, dtype=float).copy()
    rng = np.random.default_rng(seed)

    # Dense candidate pool (5,000 LHS points)
    lhs = qmc.LatinHypercube(d=len(Z_BOUNDS), seed=seed).random(n=5000)
    Z_pool = Z_BOUNDS[:, 0] + lhs * (Z_BOUNDS[:, 1] - Z_BOUNDS[:, 0])
    cand_cfgs = [decode_z(z) for z in Z_pool]
    X_pool = build_feature_matrix(cand_cfgs)

    out = []
    for k in range(n):
        gp = BayesianGPEISurrogate(seed=seed + k).fit(X_cur, y_cur)
        ei = gp.acquisition_ei(X_pool)
        mu, sig_pred = gp.predict(X_pool, return_std=True)
        for idx in np.argsort(ei)[::-1]:
            cfg = cand_cfgs[idx]
            sig = cfg_signature(cfg)
            if sig not in existing_sigs:
                existing_sigs.add(sig)
                out.append({
                    "cfg": cfg,
                    "pred_mu": float(mu[idx]),
                    "pred_std": float(sig_pred[idx]),
                    "tag": "gp_ei",
                })
                # Kriging Believer hallucination for batch diversity
                X_cur = np.vstack([X_cur, X_pool[idx:idx + 1]])
                y_cur = np.append(y_cur, float(mu[idx]))
                break
    return out


def propose_saede_ep_batch(n: int, history_cfgs: list, history_y: np.ndarray, existing_sigs: set, round_idx: int, seed: int) -> list:
    """
    Proposed Iterative SAEDE-EP Batch Proposal:
      Slot 0: SAEDE-EP on Pessimistic LCB Ensemble (exploitation + epistemic risk control)
      Slot 1: SAEDE-EP on Pareto Multi-Objective (parameter-efficient frontier)
      Slot 2: SAEDE-EP on Diversity-Aware GP-LCB / TuRBO (exploration / alternative mode)
    """
    X_cur = build_feature_matrix(history_cfgs)
    y_cur = np.asarray(history_y, dtype=float)

    lcb_model = PessimisticLCBEnsembleSurrogate(kappa=1.5, seed=seed + round_idx * 17).fit(X_cur, y_cur)
    pareto_model = ParetoMultiObjectiveSurrogate(penalty_weight=2.0, seed=seed + round_idx * 19).fit(X_cur, y_cur)
    gp_model = BayesianGPEISurrogate(seed=seed + round_idx * 23).fit(X_cur, y_cur)

    # Slot 0: Pessimistic LCB via SAEDE-EP
    res_lcb = SAEDE_EP(
        objective_fn=lambda cs: lcb_model.acquisition_lcb(build_feature_matrix(cs)),
        pop_size=60, max_gen=100, seed=seed + round_idx * 100 + 1
    ).run()

    # Slot 1: Pareto Multi-Objective via SAEDE-EP
    res_par = SAEDE_EP(
        objective_fn=lambda cs: pareto_model.acquisition_pareto(cs)[0],
        pop_size=60, max_gen=100, seed=seed + round_idx * 100 + 2
    ).run()

    # Slot 2: Exploration / UCB-EI hybrid via SAEDE-EP
    def explore_acq(cs):
        Xc = build_feature_matrix(cs)
        mu, sig = lcb_model.predict(Xc, return_std=True)
        ei = gp_model.acquisition_ei(Xc)
        return (mu - 0.5 * sig) + 0.5 * ei

    res_exp = SAEDE_EP(
        objective_fn=explore_acq,
        pop_size=60, max_gen=100, seed=seed + round_idx * 100 + 3
    ).run()

    chosen = []
    # Optional 4th slot: TuRBO trust-region local refinement when n >= 4 (4-GPU parallel saturation)
    turbo_elites = []
    if n >= 4:
        turbo_m = TuRBOTrustRegionSurrogate(tr_length=0.45, seed=seed + round_idx * 37).fit(X_cur, y_cur, cfgs=history_cfgs)
        t_cfgs, t_scores, _, _ = turbo_m.sample_trust_region_candidates(n=2500, seed=seed + round_idx * 41)
        order_t = np.argsort(t_scores)[::-1]
        seen_t = set()
        for j in order_t:
            sg = cfg_signature(t_cfgs[j])
            if sg not in seen_t:
                seen_t.add(sg)
                turbo_elites.append((t_cfgs[j], float(t_scores[j])))
            if len(turbo_elites) >= 30:
                break

    slot_specs = [
        ("saede_lcb", res_lcb["elites"]),
        ("saede_pareto", res_par["elites"]),
        ("saede_explore", res_exp["elites"]),
    ]
    if n >= 4:
        slot_specs.append(("saede_turbo", turbo_elites))

    for tag, elites in slot_specs:
        for cfg, _ in elites:
            sig = cfg_signature(cfg)
            if sig not in existing_sigs:
                existing_sigs.add(sig)
                Xc = build_feature_matrix([cfg])
                pmu, pstd = lcb_model.predict(Xc, return_std=True)
                chosen.append({
                    "cfg": cfg,
                    "pred_mu": float(pmu[0]),
                    "pred_std": float(pstd[0]),
                    "tag": tag,
                })
                break

    # Fallback if fewer than n unique
    if len(chosen) < n:
        chosen.extend(propose_random_batch(n - len(chosen), existing_sigs, seed=seed + 999))
    return chosen[:n]


def propose_individual_surrogate_champions(history_cfgs: list, history_y: np.ndarray, existing_sigs: set, seed: int = 2026) -> list:
    """Nominate top unseen candidate from each of the 9 surrogate paradigms for predicted-vs-observed calibration."""
    X = build_feature_matrix(history_cfgs)
    y = np.asarray(history_y, dtype=float)
    out = []

    for idx_m, (name, builder) in enumerate(ALL_SURROGATE_BUILDERS):
        model = builder(seed + idx_m * 31)
        if name == "TuRBO_TrustRegion":
            model.fit(X, y, cfgs=history_cfgs)
            cand_cfgs, scores, mus, sigs = model.sample_trust_region_candidates(n=3000, seed=seed + idx_m)
            for j in np.argsort(scores)[::-1]:
                cfg = cand_cfgs[j]
                sig = cfg_signature(cfg)
                if sig not in existing_sigs:
                    existing_sigs.add(sig)
                    out.append({"surrogate": name, "cfg": cfg, "pred_mu": float(mus[j]), "pred_std": float(sigs[j])})
                    break
            continue

        model.fit(X, y)
        if name == "Pessimistic_LCB":
            obj = lambda cs, m=model: m.acquisition_lcb(build_feature_matrix(cs))
        elif name == "Bayesian_GP_EI":
            obj = lambda cs, m=model: m.acquisition_ei(build_feature_matrix(cs))
        elif name == "Pareto_MultiObjective":
            obj = lambda cs, m=model: m.acquisition_pareto(cs)[0]
        else:
            obj = lambda cs, m=model: m.predict(build_feature_matrix(cs))

        res = SAEDE_EP(objective_fn=obj, pop_size=50, max_gen=80, seed=seed + idx_m * 41).run()
        for cfg, _ in res["elites"]:
            sig = cfg_signature(cfg)
            if sig not in existing_sigs:
                existing_sigs.add(sig)
                Xc = build_feature_matrix([cfg])
                pmu, pstd = model.predict(Xc, return_std=True)
                out.append({"surrogate": name, "cfg": cfg, "pred_mu": float(pmu[0]), "pred_std": float(pstd[0])})
                break
    return out
