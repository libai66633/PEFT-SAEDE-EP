# ==============================================================================
# Figure 4: 9-Surrogate 5x5 CV, OOF Calibration, Equal-Budget HPO & Extrapolation
# Science Advances Visual Craft Edition
# ==============================================================================
suppressPackageStartupMessages({
  library(ggplot2); library(patchwork); library(dplyr); library(tidyr)
  library(scales); library(ggrepel); library(readr); library(stringr)
  library(forcats); library(svglite); library(ragg)
})
if (file.exists("scripts/panel_alignment.R")) source("scripts/panel_alignment.R")

PAL_OPT <- c("Random Search" = "#94A3B8", "Standard GP-EI" = "#60A5FA", "SAEDE-EP" = "#1B365D", "Optuna TPE" = "#E69F00")
COL_INK <- "#111827"; COL_NAVY <- "#1B365D"; COL_TEAL <- "#1B9E77"; COL_ORANGE <- "#E06D2B"
COL_AMBER <- "#E69F00"; COL_RED <- "#C53030"; COL_SLATE <- "#475569"; COL_GREY <- "#94A3B8"

theme_sciadv <- function(base_size = 7.2, base_family = "Helvetica") {
  theme_classic(base_size = base_size, base_family = base_family) +
    theme(
      plot.background   = element_rect(fill = "white", colour = NA),
      panel.background  = element_rect(fill = "white", colour = NA),
      axis.line         = element_line(linewidth = 0.45, colour = COL_INK),
      axis.ticks        = element_line(linewidth = 0.40, colour = COL_INK),
      axis.ticks.length = unit(2.4, "pt"),
      axis.title        = element_text(size = base_size, colour = COL_INK),
      axis.text         = element_text(size = base_size - 0.6, colour = COL_INK),
      legend.title      = element_text(size = base_size - 0.5, face = "bold", colour = COL_INK),
      legend.text       = element_text(size = base_size - 0.85, colour = COL_INK),
      legend.key.size   = unit(7.5, "pt"),
      legend.margin     = margin(0, 0, 2, 0, unit = "pt"),
      legend.background = element_rect(fill = "transparent", colour = NA),
      plot.margin       = margin(4, 7, 4, 4, unit = "pt"),
      panel.grid        = element_blank()
    )
}
theme_set(theme_sciadv())

cv_df <- read_csv("source_data/fig4_surrogate_cv.csv", show_col_types = FALSE) %>%
  mutate(
    label = recode(str_replace_all(surrogate, "_", " "),
      "Bounded Tanh ANN" = "Bounded Tanh-ANN", "Pareto MultiObjective" = "Pareto Multi-Obj",
      "SecondOrder Hessian RSM" = "2nd-Order RSM", "Deep Manifold Kernel DKL" = "Deep Kernel (DKL)",
      "Bayesian GP EI" = "Bayesian GP-EI", "TuRBO TrustRegion" = "TuRBO Trust-Reg",
      "Stacking MetaLearner" = "Stacking Meta"
    ),
    tier = case_when(
      spearman_mean >= 0.45 ~ "Top (ρ≥0.45)",
      spearman_mean >= 0.35 ~ "Mid-tier",
      TRUE                  ~ "Low-rank"
    ),
    tier = factor(tier, levels = c("Top (ρ≥0.45)", "Mid-tier", "Low-rank")),
    label = fct_reorder(label, spearman_mean)
  )

oof_df <- read_csv("source_data/fig4_oof_predictions.csv", show_col_types = FALSE) %>%
  filter(surrogate %in% c("Bounded_Tanh_ANN", "Pessimistic_LCB", "Bayesian_GP_EI", "Stacking_MetaLearner")) %>%
  mutate(
    surrogate_lbl = recode(surrogate,
      "Bounded_Tanh_ANN"     = "Tanh-ANN (0.47)",
      "Pessimistic_LCB"      = "LCB (0.45)",
      "Bayesian_GP_EI"       = "GP-EI (0.25)",
      "Stacking_MetaLearner" = "Stacking (0.20)"
    ),
    surrogate_lbl = factor(surrogate_lbl, levels = c("Tanh-ANN (0.47)", "LCB (0.45)", "GP-EI (0.25)", "Stacking (0.20)"))
  )

hpo_df <- read_csv("source_data/fig4_hpo_equal_budget.csv", show_col_types = FALSE) %>%
  mutate(
    opt_lbl = recode(optimizer,
      "Random_Search"  = "Random\n(20.7h)", "Standard_GP_EI" = "GP-EI\n(21.5h)",
      "SAEDE_EP"       = "SAEDE-EP\n(19.2h)", "Optuna_TPE"     = "Optuna TPE\n(36.3h)"
    ),
    opt_lbl = factor(opt_lbl, levels = c("Random\n(20.7h)", "GP-EI\n(21.5h)", "SAEDE-EP\n(19.2h)", "Optuna TPE\n(36.3h)")),
    opt_key = recode(optimizer,
      "Random_Search"  = "Random Search", "Standard_GP_EI" = "Standard GP-EI",
      "SAEDE_EP"       = "SAEDE-EP", "Optuna_TPE"     = "Optuna TPE"
    )
  )

cal_df <- read_csv("source_data/fig4_surrogate_calibration.csv", show_col_types = FALSE) %>%
  mutate(
    label = recode(str_replace_all(surrogate, "_", " "),
      "Bounded Tanh ANN" = "Bounded Tanh-ANN", "Pareto MultiObjective" = "Pareto Multi-Obj",
      "SecondOrder Hessian RSM" = "2nd-Order RSM", "Deep Manifold Kernel DKL" = "Deep Kernel (DKL)",
      "Bayesian GP EI" = "Bayesian GP-EI", "TuRBO TrustRegion" = "TuRBO Trust-Reg",
      "Stacking MetaLearner" = "Stacking Meta"
    ),
    dir_grp = case_when(
      error_obs_minus_pred >= 0  ~ "Safe (≥0)",
      error_obs_minus_pred > -10 ~ "Mild bias",
      TRUE                       ~ "Severe bias"
    ),
    dir_grp = factor(dir_grp, levels = c("Safe (≥0)", "Mild bias", "Severe bias")),
    label = fct_reorder(label, error_obs_minus_pred)
  )

# Panel a: 9-surrogate CV Spearman rho with shaded top-tier zone & outlined points
p_a <- ggplot(cv_df, aes(x = spearman_mean, y = label, fill = tier, colour = tier)) +
  annotate("rect", xmin = 0.45, xmax = 0.98, ymin = 0.4, ymax = 9.6, fill = "#EFF6FF", alpha = 0.72) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = COL_GREY, linewidth = 0.42) +
  geom_vline(xintercept = 0.45, linetype = "dotted", colour = COL_NAVY, linewidth = 0.38) +
  geom_errorbar(aes(xmin = spearman_mean - spearman_std, xmax = spearman_mean + spearman_std),
                orientation = "y", width = 0.28, linewidth = 0.45) +
  geom_point(shape = 21, size = 2.35, colour = COL_INK, stroke = 0.40) +
  geom_text(aes(x = spearman_mean + spearman_std + 0.035, label = sprintf("%.3f", spearman_mean)),
            hjust = 0, size = 2.0, colour = COL_INK, fontface = "bold") +
  scale_fill_manual(values = c("Top (ρ≥0.45)" = COL_NAVY, "Mid-tier" = COL_TEAL, "Low-rank" = COL_ORANGE), name = NULL) +
  scale_colour_manual(values = c("Top (ρ≥0.45)" = COL_NAVY, "Mid-tier" = COL_TEAL, "Low-rank" = COL_ORANGE), name = NULL) +
  scale_x_continuous(limits = c(-0.26, 0.98), breaks = seq(-0.2, 0.8, 0.2)) +
  labs(x = "5×5 Repeated CV Spearman ρ (Mean ± SD)", y = NULL) +
  theme(legend.position = "top")

# Panel b: OOF Predicted vs Observed with regime shading & crisp outlined shapes
p_b <- ggplot(oof_df, aes(x = oof_pred_val_acc, y = observed_val_acc, fill = surrogate_lbl, shape = surrogate_lbl)) +
  annotate("rect", xmin = 30, xmax = 82, ymin = 28, ymax = 37, fill = "#FDECEC", alpha = 0.55) +
  annotate("rect", xmin = 56, xmax = 74, ymin = 61, ymax = 73, fill = "#EFF6FF", colour = "#BFDBFE", linewidth = 0.32, linetype = "dashed") +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = COL_SLATE, linewidth = 0.45) +
  geom_point(size = 1.95, alpha = 0.84, colour = COL_INK, stroke = 0.35) +
  annotate("text", x = 31.5, y = 69.5, label = "Healthy basin\n(33/36 runs)", hjust = 0, size = 1.95, colour = COL_NAVY, fontface = "bold", lineheight = 1.05) +
  annotate("text", x = 57.5, y = 43.2, label = "3 cliff runs: only Tanh-ANN\npredicts low (<45%)", hjust = 0, size = 1.92, colour = COL_RED, fontface = "bold", lineheight = 1.05) +
  scale_fill_manual(values = c(
    "Tanh-ANN (0.47)" = COL_NAVY, "LCB (0.45)" = COL_TEAL,
    "GP-EI (0.25)" = COL_AMBER, "Stacking (0.20)" = COL_RED
  ), name = NULL) +
  scale_shape_manual(values = c(21, 24, 22, 23), name = NULL) +
  guides(fill = guide_legend(nrow = 2), shape = guide_legend(nrow = 2)) +
  scale_x_continuous(limits = c(30, 82), breaks = seq(30, 80, 10)) +
  scale_y_continuous(limits = c(28, 76), breaks = seq(30, 75, 15)) +
  labs(x = "5×5 OOF predicted Val accuracy (%)", y = "Observed Val accuracy (%)") +
  theme(legend.position = "top")

# Panel c: Equal-budget HPO comparison with highlighted SAEDE-EP lane & outlined box/dots
hpo_sum <- hpo_df %>% group_by(opt_lbl) %>% summarise(mn = mean(val_acc_gen), mx = max(val_acc_gen), .groups = "drop")
set.seed(42)

p_c <- ggplot(hpo_df, aes(x = opt_lbl, y = val_acc_gen, fill = opt_key)) +
  annotate("rect", xmin = 2.55, xmax = 3.45, ymin = 28, ymax = 83, fill = "#EFF6FF", alpha = 0.65) +
  geom_hline(yintercept = 50, linetype = "dotted", colour = COL_RED, linewidth = 0.42) +
  geom_boxplot(width = 0.42, alpha = 0.35, outlier.shape = NA, colour = COL_INK, linewidth = 0.42) +
  geom_jitter(shape = 21, width = 0.11, size = 2.0, alpha = 0.92, colour = COL_INK, stroke = 0.38) +
  geom_point(data = hpo_sum, aes(x = opt_lbl, y = mn), shape = 23, size = 2.15,
             fill = "white", colour = COL_INK, stroke = 0.60, inherit.aes = FALSE) +
  geom_text(data = hpo_sum,
            aes(x = opt_lbl, y = 78.2, label = sprintf("Max: %.1f%%\nMean: %.1f%%", mx, mn)),
            inherit.aes = FALSE, size = 1.98, colour = COL_INK, lineheight = 1.06) +
  annotate("text", x = 1.56, y = 39.2, label = "2 rsLoRA cliff crashes\n(31.9%, 32.1%)",
           hjust = 0, size = 1.98, colour = COL_RED, fontface = "bold", lineheight = 1.05) +
  annotate("segment", x = 1.52, xend = 1.13, y = 37.6, yend = 32.8,
           colour = COL_RED, linewidth = 0.42, arrow = arrow(length = unit(3.2, "pt"))) +
  annotate("text", x = 3.0, y = 53.0, label = "Lowest cost\n0 cliffs", hjust = 0.5, size = 1.92,
           colour = COL_NAVY, fontface = "bold", lineheight = 1.05) +
  scale_fill_manual(values = PAL_OPT) +
  scale_y_continuous(limits = c(28, 84), breaks = seq(30, 75, 15)) +
  labs(x = "Optimizer (+9 adaptive runs; total adaptive GPUh)", y = "Adaptive-stage Val accuracy (%)") +
  theme(legend.position = "none")

# Panel d: Phase 3E physical calibration error with Safe green band & outlined diverging bars
p_d <- ggplot(cal_df, aes(x = error_obs_minus_pred, y = label, fill = dir_grp)) +
  annotate("rect", xmin = 0, xmax = 48, ymin = 0.4, ymax = 9.6, fill = "#ECFDF5", alpha = 0.68) +
  geom_col(width = 0.62, colour = COL_INK, linewidth = 0.35) +
  geom_vline(xintercept = 0, colour = COL_INK, linewidth = 0.50) +
  geom_text(
    aes(
      x = ifelse(error_obs_minus_pred >= 0, error_obs_minus_pred + 2.2, error_obs_minus_pred - 2.2),
      hjust = ifelse(error_obs_minus_pred >= 0, 0, 1),
      label = sprintf("%+.1f%% (%.1f%%)", error_obs_minus_pred, obs_val_acc)
    ),
    size = 1.94, colour = COL_INK
  ) +
  scale_fill_manual(values = c("Safe (≥0)" = COL_TEAL, "Mild bias" = COL_AMBER, "Severe bias" = COL_RED), name = NULL) +
  scale_x_continuous(limits = c(-108, 48), breaks = seq(-80, 40, 20)) +
  labs(x = "Calibration error: Observed − Predicted (pp)", y = NULL) +
  theme(legend.position = "top")

fig4 <- wrap_plots(p_a, p_b, p_c, p_d, ncol = 2, nrow = 2) +
  plot_annotation(tag_levels = "a") &
  theme(plot.tag = element_text(size = 8.4, face = "bold", colour = COL_INK))

w_in <- 183 / 25.4; h_in <- 146 / 25.4
py_bin <- Sys.which("python3"); if (!nzchar(py_bin)) py_bin <- Sys.which("python")
if (exists("require_patchwork_panel_alignment")) require_patchwork_panel_alignment(
  plot = fig4, manifest_path = "figures/fig4_surrogates_hpo.alignment-layout.json",
  report_path = "figures/fig4_surrogates_hpo.alignment.json", overlay_svg = "figures/fig4_surrogates_hpo.alignment.svg",
  width_in = w_in, height_in = h_in, panel_ids = c("a", "b", "c", "d"),
  audit_script = "scripts/audit_panel_alignment.py", python = py_bin,
  tolerance_pt = 1.5, gutter_tolerance_pt = 1.5, strict = TRUE
)
svglite::svglite("figures/fig4_surrogates_hpo.svg", width = w_in, height = h_in); print(fig4); dev.off()
grDevices::cairo_pdf("figures/fig4_surrogates_hpo.pdf", width = w_in, height = h_in, family = "Helvetica"); print(fig4); dev.off()
ragg::agg_png("figures/fig4_surrogates_hpo.png", width = w_in, height = h_in, units = "in", res = 600); print(fig4); dev.off()
cat("EXPORTED_R_FIG: fig4_surrogates_hpo (183 x 146 mm @ 600 DPI)\n")
