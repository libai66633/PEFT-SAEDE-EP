# ==============================================================================
# Figure 8: WP5 Qwen3-8B Cross-Architecture Transfer, Dual-Backbone Pareto & Cost
# Science Advances Visual Craft Edition — Outlined bars, sig bracket, Pareto band!
# ==============================================================================
suppressPackageStartupMessages({
  library(ggplot2); library(patchwork); library(dplyr); library(tidyr)
  library(scales); library(ggrepel); library(readr); library(stringr)
  library(forcats); library(svglite); library(ragg)
})
if (file.exists("scripts/panel_alignment.R")) source("scripts/panel_alignment.R")

PAL_MODE <- c("DoRA" = "#2B6CB0", "LoRA" = "#1B9E77", "rsLoRA" = "#E06D2B", "Zero-Shot" = "#8D99AE")
COL_INK <- "#111827"; COL_NAVY <- "#1B365D"; COL_AMBER <- "#E69F00"; COL_BLUE <- "#2B6CB0"; COL_TEAL <- "#1B9E77"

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

q_df <- read_csv("source_data/fig8_wp5_qwen3.csv", show_col_types = FALSE) %>%
  mutate(
    short_lbl = recode(group,
      "zero_shot_qwen3"        = "Zero-Shot",
      "qwen3_default_lora_r16" = "LoRA r=16",
      "qwen3_rslora_r32"       = "rsLoRA r=32",
      "qwen3_pareto_lora_r4"   = "LoRA r=4",
      "qwen3_dora_r32"         = "DoRA r=32"
    ),
    short_lbl = factor(short_lbl, levels = c("Zero-Shot", "LoRA r=16", "rsLoRA r=32", "LoRA r=4", "DoRA r=32"))
  )

par_df <- read_csv("source_data/fig8_dual_pareto.csv", show_col_types = FALSE) %>%
  mutate(
    mode = factor(mode, levels = c("DoRA", "LoRA", "rsLoRA")),
    backbone = factor(backbone, levels = c("BioMistral-7B", "Qwen3-8B")),
    pt_lbl = case_when(
      group == "qwen3_dora_r32"           ~ "Qwen3 DoRA r=32 (64.1%)",
      group == "qwen3_pareto_lora_r4"     ~ "Qwen3 LoRA r=4 (63.8%, 10.9M)",
      group == "default_lora_r16"         ~ "BioMistral LoRA r=16 (54.6%)",
      group == "optuna_tpe_adaptive_best" ~ "BioMistral 3-ep LoRA r=4 (52.9%)",
      TRUE ~ ""
    ),
    lx = case_when(
      group == "qwen3_dora_r32"           ~ 76,
      group == "qwen3_pareto_lora_r4"     ~ 9.6,
      group == "default_lora_r16"         ~ 42,
      group == "optuna_tpe_adaptive_best" ~ 9.6,
      TRUE ~ trainable_params_m
    ),
    ly = case_when(
      group == "qwen3_dora_r32"           ~ 66.2,
      group == "qwen3_pareto_lora_r4"     ~ 61.4,
      group == "default_lora_r16"         ~ 56.9,
      group == "optuna_tpe_adaptive_best" ~ 51.1,
      TRUE ~ test_acc_mean
    ),
    lh = ifelse(group %in% c("qwen3_pareto_lora_r4", "optuna_tpe_adaptive_best"), 0, 0.5)
  )

led_df <- read_csv("source_data/fig8_gpu_ledger.csv", show_col_types = FALSE) %>%
  mutate(
    phase_lbl = recode(phase,
      "phase0_baselines"          = "P0 Baselines (4)",
      "wp2_doe"                   = "P1 LHS DOE (36)",
      "wp2_hpo_comparison"        = "P3A–D HPO (36)",
      "wp2_surrogate_calibration" = "P3E Calib (9)",
      "wp3_multiseed_locked_test" = "P4 WP3 Test (18)",
      "wp4_ablations"             = "P5 WP4 Abl+SVD (21)",
      "wp5_qwen3_cross_arch"      = "P6 WP5 Qwen3 (12)"
    ),
    phase_lbl = factor(phase_lbl, levels = rev(c(
      "P0 Baselines (4)", "P1 LHS DOE (36)", "P3A–D HPO (36)",
      "P3E Calib (9)", "P4 WP3 Test (18)", "P5 WP4 Abl+SVD (21)", "P6 WP5 Qwen3 (12)"
    ))),
    pct_share = 100 * total_gpuh / sum(total_gpuh)
  )

# Panel a: Qwen3-8B Dual-Track Locked Test (rects start cleanly at x=44 -> zero off-axis stroke!)
q_long <- q_df %>%
  select(short_lbl, test_gen_mean, test_gen_std, test_lik_mean, test_lik_std) %>%
  pivot_longer(cols = c(test_gen_mean, test_lik_mean), names_to = "Track", values_to = "Acc") %>%
  mutate(
    SD = ifelse(Track == "test_gen_mean", test_gen_std, test_lik_std),
    Track = recode(Track, "test_gen_mean" = "Greedy generation", "test_lik_mean" = "Log-likelihood"),
    y_num = as.numeric(short_lbl),
    y_off = ifelse(Track == "Greedy generation", -0.175, 0.175)
  )

p_a <- ggplot(q_long, aes(y = short_lbl, fill = Track)) +
  geom_rect(aes(xmin = 44.0, xmax = Acc, ymin = y_num + y_off - 0.155, ymax = y_num + y_off + 0.155),
            colour = COL_INK, linewidth = 0.35) +
  geom_errorbar(aes(y = y_num + y_off, xmin = Acc - SD, xmax = Acc + SD),
                orientation = "y", width = 0.16, linewidth = 0.42, colour = COL_INK) +
  geom_text(aes(x = Acc + SD + 0.45, y = y_num + y_off, label = sprintf("%.1f%%", Acc)),
            hjust = 0, size = 1.92, colour = COL_INK, fontface = "bold") +
  annotate("segment", x = 70.0, xend = 70.0, y = 1.0, yend = 5.0, colour = COL_NAVY, linewidth = 0.45) +
  annotate("segment", x = 69.2, xend = 70.0, y = 1.0, yend = 1.0, colour = COL_NAVY, linewidth = 0.45) +
  annotate("segment", x = 69.2, xend = 70.0, y = 5.0, yend = 5.0, colour = COL_NAVY, linewidth = 0.45) +
  annotate("text", x = 70.6, y = 3.0, label = "+13.8 pp\n***\np<0.001", hjust = 0, size = 1.85,
           colour = COL_NAVY, fontface = "bold", lineheight = 1.02) +
  scale_fill_manual(values = c("Greedy generation" = COL_NAVY, "Log-likelihood" = "#60A5FA"), name = NULL) +
  scale_y_discrete(limits = levels(q_df$short_lbl)) +
  coord_cartesian(xlim = c(44.0, 75.5), ylim = c(0.45, 5.55)) +
  scale_x_continuous(breaks = seq(45, 70, 5), expand = expansion(mult = c(0, 0.02))) +
  labs(x = "Qwen3-8B Locked ProteinLMBench (%, 3 seeds)", y = NULL) +
  theme(legend.position = "top")

# Panel b: Parse failure rate collapse with crisp outlines & downward callout arrow
p_b <- ggplot(q_df, aes(x = short_lbl, y = parse_fail_pct, fill = mode)) +
  geom_col(width = 0.54, colour = COL_INK, linewidth = 0.38) +
  geom_text(aes(label = sprintf("%.2f%%", parse_fail_pct)), vjust = -0.45, size = 1.98, fontface = "bold", colour = COL_INK) +
  annotate("segment", x = 1.45, xend = 2.65, y = 15.8, yend = 3.6,
           colour = COL_NAVY, linewidth = 0.48, arrow = arrow(length = unit(3.5, "pt"))) +
  annotate("text", x = 3.45, y = 13.6,
           label = "−99.2% parse failures\n(118–150× reduction)\n+ true +5.3–6.2% Lik gain",
           hjust = 0.5, size = 1.95, colour = COL_NAVY, fontface = "bold", lineheight = 1.08) +
  scale_fill_manual(values = PAL_MODE) +
  scale_y_continuous(limits = c(0, 19.5), breaks = seq(0, 18, 6)) +
  labs(x = "Qwen3-8B configuration", y = "Parse failure rate (%)") +
  theme(
    legend.position = "none",
    axis.text.x = element_text(size = 5.7)
  )

# Panel c: Dual-backbone Pareto frontier with shaded backbone tiers & Pareto line!
stopifnot(all(par_df$trainable_params_m > 0))
pareto_q <- par_df %>% filter(group %in% c("qwen3_pareto_lora_r4", "qwen3_dora_r32")) %>% arrange(trainable_params_m)

p_c <- ggplot(par_df, aes(x = trainable_params_m, y = test_acc_mean, fill = mode, colour = mode, shape = backbone)) +
  annotate("rect", xmin = 8.5, xmax = 200, ymin = 62.6, ymax = 65.2, fill = "#EFF6FF", alpha = 0.72) +
  annotate("rect", xmin = 8.5, xmax = 200, ymin = 52.0, ymax = 55.8, fill = "#ECFDF5", alpha = 0.58) +
  geom_line(data = pareto_q, aes(x = trainable_params_m, y = test_acc_mean),
            inherit.aes = FALSE, linetype = "dashed", colour = COL_BLUE, linewidth = 0.45) +
  geom_errorbar(aes(ymin = test_acc_mean - test_acc_std, ymax = test_acc_mean + test_acc_std),
                width = 0.06, linewidth = 0.42) +
  geom_point(size = 2.75, colour = COL_INK, stroke = 0.42) +
  geom_text(data = filter(par_df, pt_lbl != ""),
            aes(x = lx, y = ly, label = pt_lbl, hjust = lh, colour = mode),
            size = 1.88, fontface = "bold", show.legend = FALSE) +
  scale_fill_manual(values = PAL_MODE, name = NULL) +
  scale_colour_manual(values = PAL_MODE, name = NULL) +
  scale_shape_manual(values = c("BioMistral-7B" = 21, "Qwen3-8B" = 22), name = NULL) +
  guides(fill = guide_legend(override.aes = list(shape = 21, size = 2.2)), colour = "none") +
  scale_x_log10(limits = c(8.5, 200), breaks = c(10, 20, 40, 80, 160), labels = c("10M", "20M", "40M", "80M", "160M")) +
  scale_y_continuous(limits = c(50.3, 67.6), breaks = seq(52, 66, 2)) +
  labs(x = "Trainable parameters (millions, log scale)", y = "Locked Test accuracy (%, 3 seeds)") +
  theme(legend.position = "top", legend.box = "horizontal")

# Panel d: Exact 7-phase GPU-hours ledger with crisp outlines + percentage share
led_long <- led_df %>%
  select(phase_lbl, train_gpuh, eval_gpuh, total_gpuh) %>%
  pivot_longer(cols = c(train_gpuh, eval_gpuh), names_to = "Stage", values_to = "Hours") %>%
  mutate(Stage = recode(Stage, "train_gpuh" = "Fine-tuning", "eval_gpuh" = "Evaluation"))

p_d <- ggplot(led_long, aes(x = Hours, y = phase_lbl, fill = Stage)) +
  geom_col(width = 0.60, colour = COL_INK, linewidth = 0.35) +
  geom_text(data = led_df, aes(x = total_gpuh + 2.5, y = phase_lbl,
                               label = sprintf("%.1f h (%.0f%%)", total_gpuh, pct_share)),
            inherit.aes = FALSE, hjust = 0, size = 1.92, colour = COL_INK, fontface = "bold") +
  scale_fill_manual(values = c("Fine-tuning" = COL_NAVY, "Evaluation" = COL_AMBER), name = NULL) +
  scale_x_continuous(limits = c(0, 180), breaks = seq(0, 140, 35)) +
  labs(x = "Compute cost (RTX 3090 GPUh; total = 486.6 h)", y = NULL) +
  theme(legend.position = "top")

fig8 <- wrap_plots(p_a, p_b, p_c, p_d, ncol = 2, nrow = 2) +
  plot_annotation(tag_levels = "a") &
  theme(plot.tag = element_text(size = 8.4, face = "bold", colour = COL_INK))

w_in <- 183 / 25.4; h_in <- 142 / 25.4
py_bin <- Sys.which("python3"); if (!nzchar(py_bin)) py_bin <- Sys.which("python")
if (exists("require_patchwork_panel_alignment")) require_patchwork_panel_alignment(
  plot = fig8, manifest_path = "figures/fig8_wp5_qwen3_pareto.alignment-layout.json",
  report_path = "figures/fig8_wp5_qwen3_pareto.alignment.json", overlay_svg = "figures/fig8_wp5_qwen3_pareto.alignment.svg",
  width_in = w_in, height_in = h_in, panel_ids = c("a", "b", "c", "d"),
  audit_script = "scripts/audit_panel_alignment.py", python = py_bin,
  tolerance_pt = 1.5, gutter_tolerance_pt = 1.5, strict = TRUE
)
svglite::svglite("figures/fig8_wp5_qwen3_pareto.svg", width = w_in, height = h_in); print(fig8); dev.off()
grDevices::cairo_pdf("figures/fig8_wp5_qwen3_pareto.pdf", width = w_in, height = h_in, family = "Helvetica"); print(fig8); dev.off()
ragg::agg_png("figures/fig8_wp5_qwen3_pareto.png", width = w_in, height = h_in, units = "in", res = 600); print(fig8); dev.off()
cat("EXPORTED_R_FIG: fig8_wp5_qwen3_pareto (183 x 142 mm @ 600 DPI)\n")
