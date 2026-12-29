# ==============================================================================
# Figure 6: WP4A Controlled Rank Sweep, WP4B Matched-Step 2x3 & 0.25-Epoch Curves
# Science Advances Visual Craft Edition — Deduplicated inset legend + Delta bracket!
# ==============================================================================
suppressPackageStartupMessages({
  library(ggplot2); library(patchwork); library(dplyr); library(tidyr)
  library(scales); library(ggrepel); library(readr); library(stringr)
  library(forcats); library(svglite); library(ragg)
})
if (file.exists("scripts/panel_alignment.R")) source("scripts/panel_alignment.R")

PAL_MODE <- c("DoRA" = "#2B6CB0", "LoRA" = "#1B9E77", "rsLoRA" = "#E06D2B")
COL_INK <- "#111827"; COL_NAVY <- "#1B365D"; COL_TEAL <- "#1B9E77"; COL_BLUE <- "#2B6CB0"
COL_ORANGE <- "#E06D2B"; COL_SLATE <- "#475569"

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
      legend.key.size   = unit(7.8, "pt"),
      legend.margin     = margin(0, 0, 2, 0, unit = "pt"),
      legend.background = element_rect(fill = "transparent", colour = NA),
      plot.margin       = margin(4, 7, 4, 4, unit = "pt"),
      panel.grid        = element_blank()
    )
}
theme_set(theme_sciadv())

r_df <- read_csv("source_data/fig6_wp4a_rank_sweep.csv", show_col_types = FALSE) %>%
  mutate(mode = factor(mode, levels = c("DoRA", "LoRA", "rsLoRA")))

s_df <- read_csv("source_data/fig6_wp4b_matched_step.csv", show_col_types = FALSE) %>%
  mutate(
    code = str_extract(trial_name, "G[1-6]"),
    regime = ifelse(code %in% c("G1", "G3", "G5"), "Low 1× (3.0×10⁻⁵)", "High 5.66× (1.7×10⁻⁴)"),
    regime = factor(regime, levels = c("Low 1× (3.0×10⁻⁵)", "High 5.66× (1.7×10⁻⁴)")),
    mode = factor(mode, levels = c("LoRA", "rsLoRA", "DoRA"))
  )

lc_df <- read_csv("source_data/fig6_learning_curves.csv", show_col_types = FALSE) %>%
  filter(trial_name %in% c(
    "wp4a_rank_DoRA_r64", "wp4a_rank_LoRA_r64", "wp4a_rank_rsLoRA_r64", "wp4b_step_G6_DoRA_matched5p66x"
  )) %>%
  mutate(
    curve_lbl = recode(trial_name,
      "wp4a_rank_DoRA_r64"             = "DoRA r=64",
      "wp4a_rank_LoRA_r64"             = "LoRA r=64",
      "wp4a_rank_rsLoRA_r64"           = "rsLoRA r=64",
      "wp4b_step_G6_DoRA_matched5p66x" = "G6 DoRA (5.66×)"
    ),
    curve_lbl = factor(curve_lbl, levels = c("G6 DoRA (5.66×)", "DoRA r=64", "LoRA r=64", "rsLoRA r=64"))
  )

PAL_LC <- c("G6 DoRA (5.66×)" = COL_NAVY, "DoRA r=64" = COL_BLUE, "LoRA r=64" = COL_TEAL, "rsLoRA r=64" = COL_ORANGE)

# Panel a: WP4A rank sweep with highlighted r=64 divergence column & outlined markers
p_a <- ggplot(r_df, aes(x = rank, y = val_acc_gen, colour = mode, fill = mode, shape = mode)) +
  annotate("rect", xmin = 48, xmax = 76, ymin = 65.8, ymax = 72.4, fill = "#FEF2F2", alpha = 0.65) +
  geom_line(linewidth = 0.78) +
  geom_point(size = 2.45, colour = COL_INK, stroke = 0.42) +
  annotate("text", x = 28, y = 71.85, label = "DoRA monotonic (68.0 → 70.7%)",
           hjust = 0.5, size = 1.98, colour = COL_BLUE, fontface = "bold") +
  annotate("text", x = 20, y = 66.85, label = "rsLoRA r=64 cliff\n(66.6%, Loss 0.102)",
           hjust = 0.5, size = 1.96, colour = COL_ORANGE, fontface = "bold", lineheight = 1.05) +
  scale_colour_manual(values = PAL_MODE, name = NULL) +
  scale_fill_manual(values = PAL_MODE, name = NULL) +
  scale_shape_manual(values = c("DoRA" = 24, "LoRA" = 21, "rsLoRA" = 22), name = NULL) +
  scale_x_continuous(trans = "log2", breaks = c(4, 8, 16, 32, 64), limits = c(3.6, 76)) +
  scale_y_continuous(limits = c(65.8, 72.4), breaks = seq(66, 72, 1)) +
  labs(x = "Adaptation rank r (fixed α = 2r, η = 3×10⁻⁵, E = 2)", y = "Validation MCQ accuracy (%)") +
  theme(legend.position = "top")

# Panel b: WP4B matched-step ablation (rects start cleanly at y=64 -> zero off-axis stroke!)
s_rect <- s_df %>%
  mutate(
    x_base = as.numeric(regime),
    x_off = case_when(mode == "LoRA" ~ -0.24, mode == "rsLoRA" ~ 0, TRUE ~ 0.24)
  )

p_b <- ggplot(s_rect, aes(x = regime, y = val_acc_gen, fill = mode)) +
  geom_rect(aes(xmin = x_base + x_off - 0.105, xmax = x_base + x_off + 0.105, ymin = 64.0, ymax = val_acc_gen),
            colour = COL_INK, linewidth = 0.38) +
  geom_text(aes(x = x_base + x_off, y = val_acc_gen + 0.28, label = sprintf("%.1f%%", val_acc_gen)),
            size = 1.98, fontface = "bold", colour = COL_INK) +
  annotate("segment", x = 1.76, xend = 2.24, y = 72.85, yend = 72.85, colour = COL_BLUE, linewidth = 0.45) +
  annotate("segment", x = 1.76, xend = 1.76, y = 72.55, yend = 72.85, colour = COL_BLUE, linewidth = 0.45) +
  annotate("segment", x = 2.24, xend = 2.24, y = 72.55, yend = 72.85, colour = COL_BLUE, linewidth = 0.45) +
  annotate("text", x = 2.0, y = 73.75, label = "+2.7 pp · DoRA wins\n(71.7%, PPL 1.081)",
           size = 1.96, colour = COL_BLUE, fontface = "bold", lineheight = 1.04) +
  annotate("text", x = 1.0, y = 73.55, label = "Matched 1×: identical\n(68.4–68.6%, ±0.1%)",
           size = 1.94, colour = COL_SLATE, lineheight = 1.04) +
  scale_fill_manual(values = PAL_MODE, name = NULL) +
  scale_x_discrete(limits = levels(s_df$regime)) +
  coord_cartesian(ylim = c(64.0, 74.8)) +
  scale_y_continuous(breaks = seq(64, 74, 2), expand = expansion(mult = c(0, 0.02))) +
  labs(x = "Matched effective step-size regime (r = 32, α = 32)", y = "Validation MCQ accuracy (%)") +
  theme(legend.position = "top")

# Panel c: 0.25-epoch validation accuracy dynamics (CryptoBank-style clean white-framed inset legend!)
p_c <- ggplot(lc_df, aes(x = epoch_progress, y = mcq_val_acc_gen, colour = curve_lbl, fill = curve_lbl, linetype = curve_lbl)) +
  annotate("rect", xmin = 0.18, xmax = 0.82, ymin = 14, ymax = 76, fill = "#FEF3C7", alpha = 0.45) +
  geom_line(linewidth = 0.78) +
  geom_point(shape = 21, size = 1.95, colour = COL_INK, stroke = 0.36) +
  annotate("text", x = 0.50, y = 74.0, label = "Early cliff zone", hjust = 0.5, size = 1.88, colour = "#92400E", fontface = "bold") +
  annotate("text", x = 1.04, y = 26.5, label = "Early step-size crash\n(18.7% at 0.25 ep; 32.1% at 0.5–0.75 ep)",
           hjust = 0, size = 1.88, colour = COL_ORANGE, fontface = "bold", lineheight = 1.05) +
  annotate("segment", x = 1.00, xend = 0.34, y = 24.8, yend = 19.6,
           colour = COL_ORANGE, linewidth = 0.42, arrow = arrow(length = unit(3.2, "pt"))) +
  scale_colour_manual(values = PAL_LC, name = NULL) +
  scale_fill_manual(values = PAL_LC, name = NULL) +
  scale_linetype_manual(values = c("solid", "solid", "dashed", "dotdash"), name = NULL) +
  scale_x_continuous(breaks = seq(0.25, 2.0, 0.25)) +
  scale_y_continuous(limits = c(14, 76.5), breaks = seq(20, 70, 10)) +
  labs(x = "Training progress (epochs)", y = "Validation MCQ accuracy (%)") +
  theme(
    legend.position = c(0.79, 0.44),
    legend.background = element_rect(fill = "white", colour = "#CBD5E1", linewidth = 0.35),
    legend.key.width = unit(14, "pt"),
    legend.key.height = unit(7.5, "pt"),
    legend.margin = margin(2.5, 4, 2.5, 4, unit = "pt")
  )

# Panel d: 0.25-epoch training loss dynamics (ZERO duplicated legend — identical plot area height to c!)
p_d <- ggplot(lc_df, aes(x = epoch_progress, y = train_loss, colour = curve_lbl, fill = curve_lbl, linetype = curve_lbl)) +
  annotate("rect", xmin = 0.18, xmax = 0.82, ymin = 0, ymax = 0.40, fill = "#FEF3C7", alpha = 0.45) +
  geom_line(linewidth = 0.78) +
  geom_point(shape = 21, size = 1.95, colour = COL_INK, stroke = 0.36) +
  annotate("text", x = 0.50, y = 0.382, label = "Early cliff zone", hjust = 0.5, size = 1.88, colour = "#92400E", fontface = "bold") +
  annotate("text", x = 1.42, y = 0.305, label = "rsLoRA r=64 stalls at\nTrLoss = 0.102 (3.1× higher)",
           hjust = 0.5, size = 1.95, colour = COL_ORANGE, fontface = "bold", lineheight = 1.06) +
  annotate("segment", x = 1.56, xend = 1.95, y = 0.255, yend = 0.118,
           colour = COL_ORANGE, linewidth = 0.42, arrow = arrow(length = unit(3.2, "pt"))) +
  scale_colour_manual(values = PAL_LC, name = NULL) +
  scale_fill_manual(values = PAL_LC, name = NULL) +
  scale_linetype_manual(values = c("solid", "solid", "dashed", "dotdash"), name = NULL) +
  scale_x_continuous(breaks = seq(0.25, 2.0, 0.25)) +
  scale_y_continuous(limits = c(0, 0.405), breaks = seq(0, 0.4, 0.1)) +
  labs(x = "Training progress (epochs)", y = "Training cross-entropy loss") +
  theme(legend.position = "none")

fig6 <- wrap_plots(p_a, p_b, p_c, p_d, ncol = 2, nrow = 2) +
  plot_annotation(tag_levels = "a") &
  theme(plot.tag = element_text(size = 8.4, face = "bold", colour = COL_INK))

w_in <- 183 / 25.4; h_in <- 142 / 25.4
py_bin <- Sys.which("python3"); if (!nzchar(py_bin)) py_bin <- Sys.which("python")
if (exists("require_patchwork_panel_alignment")) require_patchwork_panel_alignment(
  plot = fig6, manifest_path = "figures/fig6_wp4_ablations_curves.alignment-layout.json",
  report_path = "figures/fig6_wp4_ablations_curves.alignment.json", overlay_svg = "figures/fig6_wp4_ablations_curves.alignment.svg",
  width_in = w_in, height_in = h_in, panel_ids = c("a", "b", "c", "d"),
  audit_script = "scripts/audit_panel_alignment.py", python = py_bin,
  tolerance_pt = 1.5, gutter_tolerance_pt = 1.5, strict = TRUE
)
svglite::svglite("figures/fig6_wp4_ablations_curves.svg", width = w_in, height = h_in); print(fig6); dev.off()
grDevices::cairo_pdf("figures/fig6_wp4_ablations_curves.pdf", width = w_in, height = h_in, family = "Helvetica"); print(fig6); dev.off()
ragg::agg_png("figures/fig6_wp4_ablations_curves.png", width = w_in, height = h_in, units = "in", res = 600); print(fig6); dev.off()
cat("EXPORTED_R_FIG: fig6_wp4_ablations_curves (183 x 142 mm @ 600 DPI)\n")
