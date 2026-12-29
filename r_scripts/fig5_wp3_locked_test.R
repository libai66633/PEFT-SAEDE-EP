# ==============================================================================
# Figure 5: WP3 BioMistral-7B Locked ProteinLMBench (944 MCQs, 3 Seeds) & Stats
# Science Advances Visual Craft Edition — ZERO text-dot & ZERO text-line overlap!
# ==============================================================================
suppressPackageStartupMessages({
  library(ggplot2); library(patchwork); library(dplyr); library(tidyr)
  library(scales); library(ggrepel); library(readr); library(stringr)
  library(forcats); library(svglite); library(ragg)
})
if (file.exists("scripts/panel_alignment.R")) source("scripts/panel_alignment.R")

PAL_MODE <- c("DoRA" = "#2B6CB0", "LoRA" = "#1B9E77", "rsLoRA" = "#E06D2B")
COL_INK <- "#111827"; COL_NAVY <- "#1B365D"; COL_TEAL <- "#1B9E77"; COL_RED <- "#C53030"; COL_SLATE <- "#475569"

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

grp_df <- read_csv("source_data/fig5_wp3_groups.csv", show_col_types = FALSE) %>%
  filter(group != "zero_shot_baseline") %>%
  mutate(
    short_lbl = recode(group,
      "default_lora_r16"         = "Default LoRA (r=16, 2ep)",
      "gpei_adaptive_best"       = "GP-EI rsLoRA (r=32, 1ep)",
      "random_adaptive_best"     = "Random DoRA (r=64, 1ep)",
      "doe_champ_dora_r8"        = "DOE DoRA (r=8, 2ep)",
      "saede_adaptive_best"      = "SAEDE-EP LoRA (r=8, 2ep)",
      "optuna_tpe_adaptive_best" = "Optuna TPE LoRA (r=4, 3ep)"
    ),
    tiny_lbl = recode(group,
      "default_lora_r16"         = "Default LoRA (2ep)",
      "gpei_adaptive_best"       = "GP-EI rsLoRA (1ep)",
      "random_adaptive_best"     = "Random DoRA (1ep)",
      "doe_champ_dora_r8"        = "DOE DoRA (2ep)",
      "saede_adaptive_best"      = "SAEDE LoRA (2ep)",
      "optuna_tpe_adaptive_best" = "TPE LoRA (3ep)"
    ),
    short_lbl = fct_reorder(short_lbl, test_acc_mean),
    sig_star = ifelse(mcnemar_p_vs_zs < 0.05, "*", "")
  )

seed_df <- read_csv("source_data/fig5_wp3_seeds.csv", show_col_types = FALSE) %>%
  mutate(
    short_lbl = recode(group,
      "default_lora_r16"         = "Default LoRA (r=16, 2ep)",
      "gpei_adaptive_best"       = "GP-EI rsLoRA (r=32, 1ep)",
      "random_adaptive_best"     = "Random DoRA (r=64, 1ep)",
      "doe_champ_dora_r8"        = "DOE DoRA (r=8, 2ep)",
      "saede_adaptive_best"      = "SAEDE-EP LoRA (r=8, 2ep)",
      "optuna_tpe_adaptive_best" = "Optuna TPE LoRA (r=4, 3ep)"
    ),
    short_lbl = factor(short_lbl, levels = levels(grp_df$short_lbl))
  )

# Compute exact max x per bar (max of seed points and mean+sd) so labels NEVER touch dots!
seed_max <- seed_df %>% group_by(short_lbl) %>% summarise(max_seed = max(test_acc_gen), .groups = "drop")
grp_df <- grp_df %>%
  left_join(seed_max, by = "short_lbl") %>%
  mutate(lbl_x = pmax(test_acc_mean + test_acc_std, max_seed) + 0.32)

pw_df <- read_csv("source_data/fig5_wp3_pairwise.csv", show_col_types = FALSE) %>%
  filter(model_b == "zero_shot_baseline" | mcnemar_p < 0.05) %>%
  mutate(
    contrast = paste0(
      recode(model_a,
        "default_lora_r16" = "Default LoRA", "doe_champ_dora_r8" = "DOE DoRA r=8",
        "gpei_adaptive_best" = "GP-EI rsLoRA", "random_adaptive_best" = "Random DoRA",
        "saede_adaptive_best" = "SAEDE LoRA", "optuna_tpe_adaptive_best" = "TPE LoRA (3ep)"
      ),
      " vs ",
      recode(model_b,
        "zero_shot_baseline" = "Zero-Shot", "default_lora_r16" = "Default LoRA",
        "doe_champ_dora_r8" = "DOE DoRA r=8", "gpei_adaptive_best" = "GP-EI rsLoRA",
        "random_adaptive_best" = "Random DoRA", "optuna_tpe_adaptive_best" = "TPE LoRA (3ep)"
      )
    ),
    sig_cls = case_when(
      mcnemar_p < 0.05 & diff_pct > 0 ~ "Gain (p<0.05)",
      mcnemar_p < 0.05 & diff_pct < 0 ~ "Drop (p<0.05)",
      TRUE                            ~ "n.s. (p≥0.05)"
    ),
    sig_cls = factor(sig_cls, levels = c("Gain (p<0.05)", "Drop (p<0.05)", "n.s. (p≥0.05)")),
    contrast = fct_reorder(contrast, diff_pct),
    # Put negative-contrast p-values cleanly RIGHT of x=0 (x=0.40) so ZERO touch the dashed zero line!
    p_x = ifelse(diff_pct < 0, 0.36, ci95_high + 0.30)
  )

# Panel a: Outlined leaderboard starting cleanly at x=48.0 + white-filled seed dots + zero-overlap right labels
grp_a <- grp_df %>% mutate(y_num = as.numeric(short_lbl))
p_a <- ggplot(grp_a, aes(y = short_lbl, fill = mode)) +
  geom_rect(aes(xmin = 48.0, xmax = test_acc_mean, ymin = y_num - 0.28, ymax = y_num + 0.28),
            alpha = 0.88, colour = COL_INK, linewidth = 0.38) +
  geom_vline(xintercept = 51.69, linetype = "dashed", colour = COL_RED, linewidth = 0.48) +
  annotate("text", x = 51.90, y = 6.62, label = "Zero-Shot 51.69%",
           hjust = 0, size = 1.98, colour = COL_RED, fontface = "bold") +
  geom_errorbar(aes(xmin = test_acc_mean - test_acc_std, xmax = test_acc_mean + test_acc_std),
                orientation = "y", width = 0.22, linewidth = 0.45, colour = COL_INK) +
  geom_point(data = seed_df, aes(x = test_acc_gen, y = short_lbl),
             inherit.aes = FALSE, shape = 21, size = 1.55, fill = "white", colour = COL_INK, stroke = 0.55) +
  geom_text(aes(x = lbl_x, label = sprintf("%.2f±%.2f%%%s", test_acc_mean, test_acc_std, sig_star)),
            hjust = 0, size = 1.94, colour = COL_INK, fontface = "bold") +
  scale_fill_manual(values = PAL_MODE, name = NULL) +
  scale_y_discrete(limits = levels(grp_df$short_lbl)) +
  coord_cartesian(xlim = c(48.0, 60.8), ylim = c(0.45, 7.0)) +
  scale_x_continuous(breaks = seq(49, 59, 2), expand = expansion(mult = c(0, 0.02))) +
  labs(x = "Locked ProteinLMBench accuracy (%, 3 seeds)", y = NULL) +
  theme(legend.position = "top")

# Panel b: In-Domain Val vs OOD Locked Test — wide-open non-overlapping labels + clean right margin!
grp_b <- grp_df %>%
  mutate(
    lx = case_when(
      group == "default_lora_r16"         ~ 68.26,
      group == "gpei_adaptive_best"       ~ 69.36,
      group == "random_adaptive_best"     ~ 69.92,
      group == "doe_champ_dora_r8"        ~ 70.50,
      group == "saede_adaptive_best"      ~ 70.20,
      group == "optuna_tpe_adaptive_best" ~ 68.70
    ),
    ly = case_when(
      group == "default_lora_r16"         ~ 55.86,
      group == "gpei_adaptive_best"       ~ 56.38,
      group == "random_adaptive_best"     ~ 55.72,
      group == "doe_champ_dora_r8"        ~ 55.12,
      group == "saede_adaptive_best"      ~ 53.05,
      group == "optuna_tpe_adaptive_best" ~ 52.12
    ),
    lh = case_when(
      group == "default_lora_r16"     ~ 0,
      group == "random_adaptive_best" ~ 0,
      group == "saede_adaptive_best"  ~ 0,
      TRUE                            ~ 0.5
    )
  )

p_b <- ggplot(grp_b, aes(x = val_acc_mean, y = test_acc_mean, fill = mode, colour = mode, shape = factor(epochs))) +
  annotate("rect", xmin = 68.25, xmax = 71.35, ymin = 51.35, ymax = 51.69, fill = "#FDECEC", alpha = 0.60) +
  geom_hline(yintercept = 51.69, linetype = "dashed", colour = COL_SLATE, linewidth = 0.45) +
  geom_errorbar(aes(ymin = test_acc_mean - test_acc_std, ymax = test_acc_mean + test_acc_std),
                width = 0.055, linewidth = 0.40, alpha = 0.80) +
  geom_errorbar(aes(xmin = val_acc_mean - val_acc_std, xmax = val_acc_mean + val_acc_std),
                orientation = "y", width = 0.065, linewidth = 0.40, alpha = 0.80) +
  annotate("segment", x = 69.90, xend = 69.64, y = 55.58, yend = 54.60, colour = "#94A3B8", linewidth = 0.32) +
  geom_point(size = 2.65, colour = COL_INK, stroke = 0.45) +
  geom_text(aes(x = lx, y = ly, label = tiny_lbl, colour = mode, hjust = lh), size = 1.90, fontface = "bold", show.legend = FALSE) +
  annotate("text", x = 69.65, y = 52.12, label = "3-ep OOD overfitting\n(TrLoss = 0.0078, p=0.021)",
           hjust = 0, size = 1.92, colour = COL_RED, fontface = "bold", lineheight = 1.04) +
  scale_fill_manual(values = PAL_MODE, name = NULL) +
  scale_colour_manual(values = PAL_MODE, name = NULL) +
  scale_shape_manual(values = c("1" = 22, "2" = 21, "3" = 24), name = "E") +
  guides(fill = guide_legend(override.aes = list(shape = 21, size = 2.1)), colour = "none") +
  scale_x_continuous(limits = c(68.20, 71.40), breaks = seq(68.5, 71.0, 0.5)) +
  scale_y_continuous(limits = c(51.35, 56.70), breaks = seq(52, 56, 1)) +
  labs(x = "In-domain MCQ-Val accuracy (%, 3 seeds)", y = "OOD Locked Test accuracy (%)") +
  theme(
    legend.position = "top", legend.box = "horizontal",
    legend.spacing.x = unit(2.0, "pt"),
    legend.margin = margin(0, 8, 2, 0, unit = "pt")
  )

# Panel c: Pairwise Exact McNemar forest plot (ZERO p-value / zero-line overlap!)
p_c <- ggplot(pw_df, aes(x = diff_pct, y = contrast, fill = sig_cls, colour = sig_cls)) +
  annotate("rect", xmin = 0, xmax = 8.4, ymin = 0.4, ymax = 10.6, fill = "#F0FDF4", alpha = 0.48) +
  annotate("rect", xmin = -5.0, xmax = 0, ymin = 0.4, ymax = 10.6, fill = "#FEF2F2", alpha = 0.42) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = COL_INK, linewidth = 0.48) +
  geom_errorbar(aes(xmin = ci95_low, xmax = ci95_high), orientation = "y", width = 0.28, linewidth = 0.45) +
  geom_point(shape = 21, size = 2.25, colour = COL_INK, stroke = 0.40) +
  geom_text(aes(x = p_x, label = sprintf("p=%.3f", mcnemar_p),
                colour = ifelse(mcnemar_p < 0.05 & diff_pct < 0, "Drop (p<0.05)",
                         ifelse(mcnemar_p < 0.05 & diff_pct > 0, "Gain (p<0.05)", "n.s. (p≥0.05)"))),
            hjust = 0, size = 1.92, fontface = "bold", show.legend = FALSE) +
  scale_fill_manual(values = c("Gain (p<0.05)" = COL_TEAL, "Drop (p<0.05)" = COL_RED, "n.s. (p≥0.05)" = COL_SLATE), name = NULL) +
  scale_colour_manual(values = c("Gain (p<0.05)" = COL_TEAL, "Drop (p<0.05)" = COL_RED, "n.s. (p≥0.05)" = COL_SLATE), name = NULL) +
  scale_x_continuous(limits = c(-5.0, 8.4), breaks = seq(-4, 6, 2)) +
  labs(x = "Paired accuracy difference Δ (pp, 95% Bootstrap CI)", y = NULL) +
  theme(legend.position = "top")

# Panel d: Dual-track Locked Test + Agreement (rects start cleanly at x=50.0 -> zero off-axis stroke!)
dual_df <- grp_df %>%
  select(short_lbl, test_acc_mean, test_lik_mean, agreement_vs_zs) %>%
  pivot_longer(cols = c(test_acc_mean, test_lik_mean), names_to = "Track", values_to = "Acc") %>%
  mutate(
    Track = recode(Track, "test_acc_mean" = "Greedy generation", "test_lik_mean" = "Log-likelihood"),
    y_num = as.numeric(short_lbl),
    y_off = ifelse(Track == "Greedy generation", -0.17, 0.17)
  )

p_d <- ggplot(dual_df, aes(y = short_lbl, fill = Track)) +
  geom_rect(aes(xmin = 50.0, xmax = Acc, ymin = y_num + y_off - 0.15, ymax = y_num + y_off + 0.15),
            colour = COL_INK, linewidth = 0.35) +
  geom_text(data = grp_df,
            aes(x = pmax(test_acc_mean, test_lik_mean) + 0.24, y = short_lbl,
                label = sprintf("Agree %.1f%%", agreement_vs_zs)),
            inherit.aes = FALSE, hjust = 0, size = 1.94, colour = COL_SLATE, fontface = "bold") +
  scale_fill_manual(values = c("Greedy generation" = COL_NAVY, "Log-likelihood" = "#60A5FA"), name = NULL) +
  scale_y_discrete(limits = levels(grp_df$short_lbl)) +
  coord_cartesian(xlim = c(50.0, 58.3), ylim = c(0.45, 6.55)) +
  scale_x_continuous(breaks = seq(50, 56, 2), expand = expansion(mult = c(0, 0.02))) +
  labs(x = "Locked Test accuracy (%; baseline agreement)", y = NULL) +
  theme(legend.position = "top")

fig5 <- wrap_plots(p_a, p_b, p_c, p_d, ncol = 2, nrow = 2) +
  plot_annotation(tag_levels = "a") &
  theme(plot.tag = element_text(size = 8.4, face = "bold", colour = COL_INK))

w_in <- 183 / 25.4; h_in <- 146 / 25.4
py_bin <- Sys.which("python3"); if (!nzchar(py_bin)) py_bin <- Sys.which("python")
if (exists("require_patchwork_panel_alignment")) require_patchwork_panel_alignment(
  plot = fig5, manifest_path = "figures/fig5_wp3_locked_test.alignment-layout.json",
  report_path = "figures/fig5_wp3_locked_test.alignment.json", overlay_svg = "figures/fig5_wp3_locked_test.alignment.svg",
  width_in = w_in, height_in = h_in, panel_ids = c("a", "b", "c", "d"),
  audit_script = "scripts/audit_panel_alignment.py", python = py_bin,
  tolerance_pt = 1.5, gutter_tolerance_pt = 1.5, strict = TRUE
)
svglite::svglite("figures/fig5_wp3_locked_test.svg", width = w_in, height = h_in); print(fig5); dev.off()
grDevices::cairo_pdf("figures/fig5_wp3_locked_test.pdf", width = w_in, height = h_in, family = "Helvetica"); print(fig5); dev.off()
ragg::agg_png("figures/fig5_wp3_locked_test.png", width = w_in, height = h_in, units = "in", res = 600); print(fig5); dev.off()
cat("EXPORTED_R_FIG: fig5_wp3_locked_test (183 x 146 mm @ 600 DPI)\n")
