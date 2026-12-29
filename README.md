# Surrogate-Assisted Evolutionary Hyperparameter Optimization and Spectral Weight Dynamics of Low-Rank Adaptation in Domain Foundation Models

Official data and code repository accompanying the manuscript submitted to *Neurocomputing*:

> **Surrogate-Assisted Evolutionary Hyperparameter Optimization and Spectral Weight Dynamics of Low-Rank Adaptation in Domain Foundation Models**  
> Wenjun Yang, Bingkun Ren, Dewei Bao, Fangfei Mou, Yida Lu, Pengrui Cheng, Shir Li Wang\*, Ming Li\*\*  
> *Heihe University; Sultan Idris Education University; University of Electronic Science and Technology of China; Dongbei University of Finance and Economics*

---

## Overview

This repository provides the complete **17 tidy Source Data CSV files**, **reproducible R (`ggplot2`/`patchwork`) figure scripts**, and **Python PEFT/SAEDE-EP/QR-SVD analysis scripts** covering all **136 completed physical fine-tuning and evaluation runs (486.59 RTX 3090 GPU-hours, 0 failures, 0 OOM)** across `BioMistral-7B` and `Qwen3-8B` under unified 4-bit NF4 double quantization, `bfloat16` compute precision, and a strict zero-leakage evaluation firewall on `ProteinLMBench` (944 MCQs).

### Key Quantitative Findings

| Phase | Scope | Runs | GPUh | Headline Finding |
| :--- | :--- | :---: | :---: | :--- |
| **Phase 0** | Dual-backbone zero-shot & default PEFT | 4 | 9.13 | Zero-shot: `BioMistral-7B` 51.69%, `Qwen3-8B` 50.32% (16.53% parse fail) |
| **Phase 1–2** | Orthogonal LHS DOE + SALib Sobol | 36 | 131.42 | PEFT mode (35.6%) + LR (32.6%) + alpha (24.9%) = **93.1%** variance; rsLoRA cliff at $\log_{10}(\gamma\cdot\eta) \ge -3.2$ |
| **Phase 3A–3D** | Equal-budget HPO ($B = 36 + 9 = 45$) | 36 | 102.95 | **Iterative SAEDE-EP**: 0 cliffs, lowest adaptive compute (**19.2 GPUh**, 47% less than Optuna TPE) |
| **Phase 3E** | 9-surrogate physical calibration | 9 | 38.62 | Bounded Tanh-ANN (+0.35 pp) & Pessimistic LCB (+1.86 pp) stay safe; GP-EI (-9.48 pp), RSM (-14.75 pp), Stacking (-67.39 pp) over-predict |
| **WP3** | Locked 3-seed OOD (`BioMistral-7B`) | 18 | 63.90 | 1–2 ep PEFT gains +2.7 to +2.9 pp (Default LoRA 54.63%, $p=0.0426$); 3-ep TPE overfits (-2.44 pp, $p=0.021$) |
| **WP4A–4C** | Controlled ablations & exact QR-SVD | 21 | 100.29 | rsLoRA $r=64$ is early step divergence (6.8x Frob, 44.7x dir); DoRA peaks at **71.70%** (PPL 1.081) under 5.66x step via 6.6x norm decoupling |
| **WP5** | Cross-architecture 3-seed (`Qwen3-8B`) | 12 | 40.29 | **DoRA $r=32$** ranks #1 (**64.09%**, $p=1.38\times 10^{-18}$); **Pareto LoRA $r=4$** retains **98.2%** gain with **8.1x fewer parameters** |
| **Total** | **Full zero-leakage study** | **136** | **486.59** | **0 failures, 0 OOM** |

---

## Repository Structure

```text
PEFT-SAEDE-EP/
├── README.md
├── LICENSE
├── source_data/                  # 17 tidy CSV source datasets tracing Figures 3–8
│   ├── fig3_doe_runs.csv
│   ├── fig3_sobol_sensitivity.csv
│   ├── fig4_surrogate_cv.csv
│   ├── fig4_oof_predictions.csv
│   ├── fig4_hpo_equal_budget.csv
│   ├── fig4_surrogate_calibration.csv
│   ├── fig5_wp3_groups.csv
│   ├── fig5_wp3_seeds.csv
│   ├── fig5_wp3_pairwise.csv
│   ├── fig6_wp4a_rank_sweep.csv
│   ├── fig6_wp4b_matched_step.csv
│   ├── fig6_learning_curves.csv
│   ├── fig7_svd_summary.csv
│   ├── fig7_svd_spectra.csv
│   ├── fig8_wp5_qwen3.csv
│   ├── fig8_dual_pareto.csv
│   └── fig8_gpu_ledger.csv
├── r_scripts/                    # Self-contained R (ggplot2 + patchwork) plotting scripts
│   ├── common_theme.R
│   ├── fig3_doe_sobol.R
│   ├── fig4_surrogates_hpo.R
│   ├── fig5_wp3_locked_test.R
│   ├── fig6_wp4_ablations_curves.R
│   ├── fig7_wp4c_svd_mechanics.R
│   └── fig8_wp5_qwen3_pareto.R
└── code/                         # Core PEFT fine-tuning, SAEDE-EP HPO, and QR-SVD scripts
    ├── worker_peft.py            # Unified 4-bit NF4 + bf16 QLoRA/rsLoRA/DoRA training & dual-track eval
    ├── orchestrator_3gpu.py      # Multi-GPU parallel experimental scheduler (Phases 0–6)
    ├── surrogates_and_saede.py   # 9-surrogate 5x5 CV benchmark, SALib Sobol, and Iterative SAEDE-EP
    └── analyze_svd_and_stats.py  # Exact low-rank QR-SVD geometry & Exact McNemar / bootstrap tests
```

---

## Reproducing the Figures (R)

All quantitative manuscript figures (Figures 3–8) can be reproduced directly from `source_data/` using R (>= 4.3) with `ggplot2`, `patchwork`, `dplyr`, `tidyr`, `scales`, `ggrepel`, `readr`, `stringr`, `forcats`, `svglite`, and `ragg`:

```bash
Rscript r_scripts/fig3_doe_sobol.R
Rscript r_scripts/fig4_surrogates_hpo.R
Rscript r_scripts/fig5_wp3_locked_test.R
Rscript r_scripts/fig6_wp4_ablations_curves.R
Rscript r_scripts/fig7_wp4c_svd_mechanics.R
Rscript r_scripts/fig8_wp5_qwen3_pareto.R
```

## Reproducing the Experiments (Python / PyTorch)

Key dependencies: `torch`, `transformers`, `peft`, `bitsandbytes`, `scikit-learn`, `scipy`, `SALib`, `optuna`, `xgboost`.

1. Download the publicly available base models (`BioMistral/BioMistral-7B` and `Qwen/Qwen3-8B`) and upstream datasets (`pfai_answeronly` and `ProteinLMBench`).
2. Run the 3-tier deduplication and unified training pipeline via `code/worker_peft.py` and `code/orchestrator_3gpu.py`.
3. Run 9-surrogate 5x5 CV, Sobol decomposition, and Iterative SAEDE-EP via `code/surrogates_and_saede.py`.
4. Run exact low-rank QR-SVD spectral weight audits and paired McNemar/bootstrap tests via `code/analyze_svd_and_stats.py`.

---

## License

This project is released under the MIT License (see [LICENSE](LICENSE)).
