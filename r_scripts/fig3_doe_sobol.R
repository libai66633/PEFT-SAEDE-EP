# ==============================================================================
# Figure 3: Orthogonal LHS DOE Landscape, Step-Size Cliff & Sobol Decomposition
# Science Advances Visual Craft Edition (outlined marks, subtle grid, math expr)
# ==============================================================================
suppressPackageStartupMessages({
  library(ggplot2); library(patchwork); library(dplyr); library(tidyr)
  library(scales); library(ggrepel); library(readr); library(stringr)
  library(forcats); library(svglite); library(ragg)
})
if (file.exists("scripts/panel_alignment.R")) source("scripts/panel_alignment.R")

PAL_MODE <- c("DoRA" = "#2B6CB0", "LoRA" = "#1B9E77", "rsLoRA" = "#E06D2B", "Zero-Shot" = "#64748B")
COL_INK <- "#111827"; COL_NAVY <- "#1B365D"; COL_TEAL <- "#1B9E77"; COL_BLUE <- "#2B6CB0"
COL_ORANGE <- "#E06D2B"; COL_RED <- "#C53030"; COL_SLATE <- "#475569"

theme_sciadv <- function(base_size = 7.3, base_family = "Helvetica") {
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
      legend.text       = element_text(size = base_size - 0.8, colour = COL_INK),
      legend.key.size   = unit(7.8, "pt"),
      legend.margin     = margin(0, 0, 2, 0, unit = "pt"),
      legend.box.margin = margin(0, 0, 0, 0, unit = "pt"),
      legend.background = element_rect(fill = "transparent", colour = NA),
      plot.margin       = margin(4, 7, 4, 4, unit = "pt"),
      panel.grid        = element_blank()
    )
}
theme_set(theme_sciadv())

doe <- read_csv("source_data/fig3_doe_runs.csv", show_col_types = FALSE) %>%
  mutate(mode = factor(mode, levels = c("LoRA", "DoRA", "rsLoRA")))

sob <- read_csv("source_data/fig3_sobol_sensitivity.csv", show_col_types = FALSE) %>%
  mutate(
    param_label = recode(parameter,
      "PEFT Mode" = "PEFT mode", "Learning Rate (eta)" = "Learning rate (η)",
      "Alpha (alpha)" = "Scaling α", "Epochs (E)" = "Epochs (E)",
      "Rank (r)" = "Rank (r)", "Grad Clip" = "Grad clip"
    ),
    param_label = fct_reorder(param_label, ST)
  )

med_tbl <- doe %>%
  group_by(mode) %>%
  summarise(med = median(val_acc_gen), mn = mean(val_acc_gen), .groups = "drop")

set.seed(42)

# Panel a: Outlined boxplot + outlined jittered points + mean diamond
p_a <- ggplot(doe, aes(x = mode, y = val_acc_gen, fill = mode)) +
  geom_hline(yintercept = 40.3, linetype = "dashed", colour = COL_SLATE, linewidth = 0.45) +
  geom_boxplot(width = 0.44, alpha = 0.34, outlier.shape = NA, colour = COL_INK, linewidth = 0.42) +
  geom_jitter(shape = 21, width = 0.11, size = 1.95, alpha = 0.92, colour = COL_INK, stroke = 0.38) +
  geom_point(data = med_tbl, aes(x = mode, y = mn), shape = 23, size = 2.2,
             fill = "white", colour = COL_INK, stroke = 0.60, inherit.aes = FALSE) +
  annotate("text", x = 0.56, y = 43.3, label = "Zero-Shot Val (40.3%)",
           hjust = 0, size = 2.05, colour = COL_SLATE, fontface = "italic") +
  geom_text(data = med_tbl,
            aes(x = mode, y = 77.6, label = sprintf("Med: %.1f%%\nMean: %.1f%%", med, mn)),
            inherit.aes = FALSE, size = 2.02, colour = COL_INK, lineheight = 1.08) +
  scale_fill_manual(values = PAL_MODE) +
  scale_y_continuous(limits = c(28, 83), breaks = seq(30, 75, 15)) +
  labs(x = "PEFT adaptation mode (n = 12 LHS runs each)", y = "Validation MCQ accuracy (%)") +
  theme(legend.position = "none")

# Panel b: Step-size cliff threshold with proper math expression & outlined symbols
p_b <- ggplot(doe, aes(x = log10_eff_step, y = val_acc_gen, fill = mode, shape = mode)) +
  annotate("rect", xmin = -3.2, xmax = -1.85, ymin = 28, ymax = 76, fill = "#FDECEC", alpha = 0.72) +
  geom_vline(xintercept = -3.2, linetype = "dashed", colour = COL_RED, linewidth = 0.50) +
  geom_point(size = 2.25, alpha = 0.92, colour = COL_INK, stroke = 0.40) +
  annotate("text", x = -3.08, y = 48.0,
           label = "rsLoRA cliff regime\nlog\u2081\u2080(\u03b3\u00b7\u03b7) \u2265 \u22123.2\n(3 runs collapse ~32%)",
           hjust = 0, size = 2.02, colour = COL_RED, fontface = "bold", lineheight = 1.08) +
  scale_fill_manual(values = PAL_MODE, name = NULL) +
  scale_shape_manual(values = c("LoRA" = 21, "DoRA" = 24, "rsLoRA" = 22), name = NULL) +
  scale_x_continuous(limits = c(-5.45, -1.85), breaks = seq(-5.0, -2.0, 0.5)) +
  scale_y_continuous(limits = c(28, 76), breaks = seq(30, 75, 15)) +
  labs(x = bquote("Effective step scale " * log[10](gamma %.% eta)), y = "Validation MCQ accuracy (%)") +
  theme(legend.position = "top")

# Panel c: Optimization stability basin with shaded basin + outlined bubbles
p_c <- ggplot(doe, aes(x = final_train_loss, y = sft_val_ppl, fill = mode, size = trainable_params_m)) +
  annotate("rect", xmin = -0.04, xmax = 0.24, ymin = 1.072, ymax = 1.220,
           fill = "#EFF6FF", colour = "#BFDBFE", linewidth = 0.35, linetype = "dashed") +
  geom_point(shape = 21, alpha = 0.88, colour = COL_INK, stroke = 0.36) +
  annotate("text", x = 0.40, y = 1.193, label = "Diverged rsLoRA cliff\n(TrLoss = 1.27, Val = 31.8%)",
           hjust = 0, size = 2.00, colour = COL_RED, fontface = "bold", lineheight = 1.08) +
  annotate("segment", x = 1.06, xend = 1.23, y = 1.186, yend = 1.186,
           colour = COL_RED, linewidth = 0.42, arrow = arrow(length = unit(3.2, "pt"))) +
  annotate("text", x = 0.29, y = 1.086, label = "Healthy basin (33/36 runs:\nPPL 1.08–1.21, Val 64–71.6%)",
           hjust = 0, size = 2.00, colour = COL_NAVY, fontface = "bold", lineheight = 1.08) +
  scale_fill_manual(values = PAL_MODE, name = NULL) +
  scale_size_continuous(range = c(1.5, 4.0), breaks = c(15, 50, 150), name = "Params (M)") +
  guides(fill = guide_legend(override.aes = list(size = 2.5))) +
  scale_x_continuous(limits = c(-0.04, 1.35), breaks = seq(0, 1.2, 0.3)) +
  scale_y_continuous(limits = c(1.068, 1.226), breaks = seq(1.08, 1.22, 0.04)) +
  labs(x = "Final training cross-entropy loss", y = "SFT validation perplexity (PPL)") +
  theme(legend.position = "top", legend.box = "horizontal")

# Panel d: Outlined grouped Sobol bars + Top-3 variance bracket
sob_long <- sob %>%
  select(param_label, S1, S1_conf, ST, ST_conf, ST_pct) %>%
  pivot_longer(cols = c(S1, ST), names_to = "Index", values_to = "Val") %>%
  mutate(
    Conf = ifelse(Index == "S1", S1_conf, ST_conf),
    Index = factor(Index, levels = c("S1", "ST"), labels = c("First-order (S1)", "Total-effect (ST)"))
  )

p_d <- ggplot(sob_long, aes(x = Val, y = param_label, fill = Index)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.64, colour = COL_INK, linewidth = 0.35) +
  geom_errorbar(aes(xmin = pmax(0, Val - Conf), xmax = Val + Conf),
                orientation = "y", position = position_dodge(width = 0.72),
                width = 0.22, linewidth = 0.36, colour = COL_INK) +
  geom_text(data = sob, aes(x = ST + ST_conf + 0.022, y = param_label, label = sprintf("%.1f%%", ST_pct)),
            inherit.aes = FALSE, hjust = 0, size = 2.02, colour = COL_NAVY, fontface = "bold") +
  annotate("segment", x = 0.755, xend = 0.755, y = 3.7, yend = 6.3, colour = COL_NAVY, linewidth = 0.45) +
  annotate("segment", x = 0.735, xend = 0.755, y = 3.7, yend = 3.7, colour = COL_NAVY, linewidth = 0.45) +
  annotate("segment", x = 0.735, xend = 0.755, y = 6.3, yend = 6.3, colour = COL_NAVY, linewidth = 0.45) +
  annotate("text", x = 0.775, y = 5.0, label = "Top-3:\n93.1%", hjust = 0, size = 1.98,
           colour = COL_NAVY, fontface = "bold", lineheight = 1.05) +
  scale_fill_manual(values = c("First-order (S1)" = "#93C5FD", "Total-effect (ST)" = COL_NAVY), name = NULL) +
  scale_x_continuous(limits = c(0, 0.89), breaks = seq(0, 0.7, 0.1)) +
  labs(x = "Sobol variance sensitivity index (95% CI)", y = NULL) +
  theme(legend.position = "top")

fig3 <- wrap_plots(p_a, p_b, p_c, p_d, ncol = 2, nrow = 2) +
  plot_annotation(tag_levels = "a") &
  theme(plot.tag = element_text(size = 8.4, face = "bold", colour = COL_INK))

w_in <- 183 / 25.4; h_in <- 138 / 25.4
py_bin <- Sys.which("python3"); if (!nzchar(py_bin)) py_bin <- Sys.which("python")
if (exists("require_patchwork_panel_alignment")) require_patchwork_panel_alignment(
  plot = fig3, manifest_path = "figures/fig3_doe_sobol.alignment-layout.json",
  report_path = "figures/fig3_doe_sobol.alignment.json", overlay_svg = "figures/fig3_doe_sobol.alignment.svg",
  width_in = w_in, height_in = h_in, panel_ids = c("a", "b", "c", "d"),
  audit_script = "scripts/audit_panel_alignment.py", python = py_bin,
  tolerance_pt = 1.5, gutter_tolerance_pt = 1.5, strict = TRUE
)
svglite::svglite("figures/fig3_doe_sobol.svg", width = w_in, height = h_in); print(fig3); dev.off()
grDevices::cairo_pdf("figures/fig3_doe_sobol.pdf", width = w_in, height = h_in, family = "Helvetica"); print(fig3); dev.off()
ragg::agg_png("figures/fig3_doe_sobol.png", width = w_in, height = h_in, units = "in", res = 600); print(fig3); dev.off()
cat("EXPORTED_R_FIG: fig3_doe_sobol (183 x 138 mm @ 600 DPI)\n")
