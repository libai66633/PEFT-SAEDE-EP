# ==============================================================================
# Figure 7: WP4C Exact QR-SVD Weight-Matrix Spectral & Decoupling Mechanics
# Science Advances Visual Craft Edition — Proper math typography & fixed legend!
# ==============================================================================
suppressPackageStartupMessages({
  library(ggplot2); library(patchwork); library(dplyr); library(tidyr)
  library(scales); library(ggrepel); library(readr); library(stringr)
  library(forcats); library(svglite); library(ragg)
})
if (file.exists("scripts/panel_alignment.R")) source("scripts/panel_alignment.R")

PAL_MODE <- c("DoRA" = "#2B6CB0", "LoRA" = "#1B9E77", "rsLoRA" = "#E06D2B")
COL_INK <- "#111827"; COL_BLUE <- "#2B6CB0"; COL_ORANGE <- "#E06D2B"; COL_SLATE <- "#475569"

# base_size = 7.5 ensures all bquote() subscripts/superscripts stay strictly >= 5.15 pt!
theme_sciadv <- function(base_size = 7.4, base_family = "Helvetica") {
  theme_classic(base_size = base_size, base_family = base_family) +
    theme(
      plot.background   = element_rect(fill = "white", colour = NA),
      panel.background  = element_rect(fill = "white", colour = NA),
      axis.line         = element_line(linewidth = 0.45, colour = COL_INK),
      axis.ticks        = element_line(linewidth = 0.40, colour = COL_INK),
      axis.ticks.length = unit(2.4, "pt"),
      axis.title        = element_text(size = base_size, colour = COL_INK),
      axis.text         = element_text(size = base_size - 0.7, colour = COL_INK),
      legend.title      = element_text(size = base_size - 0.6, face = "bold", colour = COL_INK),
      legend.text       = element_text(size = base_size - 0.9, colour = COL_INK),
      legend.key.size   = unit(7.8, "pt"),
      legend.margin     = margin(0, 0, 2, 0, unit = "pt"),
      legend.background = element_rect(fill = "transparent", colour = NA),
      plot.margin       = margin(4, 7, 4, 4, unit = "pt"),
      panel.grid        = element_blank()
    )
}
theme_set(theme_sciadv())

svd_df <- read_csv("source_data/fig7_svd_summary.csv", show_col_types = FALSE) %>%
  mutate(mode = factor(mode, levels = c("DoRA", "LoRA", "rsLoRA")))

spec_df <- read_csv("source_data/fig7_svd_spectra.csv", show_col_types = FALSE) %>%
  filter(exp_type == "WP4A", rank %in% c(32, 64)) %>%
  mutate(mode = factor(mode, levels = c("DoRA", "LoRA", "rsLoRA")), rank_lbl = paste0("r=", rank))

svd_a <- svd_df %>% filter(exp_type == "WP4A")
stopifnot(all(svd_a$dir_shift_1e4 > 0))

svd_b <- svd_df %>%
  filter(exp_type == "WP4B") %>%
  mutate(
    code = str_extract(checkpoint, "G[1-6]"),
    step_grp = ifelse(code %in% c("G1", "G3", "G5"), "1× step", "5.66× step"),
    pt_lbl = paste0(code, " ", mode, ifelse(code %in% c("G1", "G3", "G5"), " (1×)", " (5.66×)")),
    lx = case_when(
      code == "G1" ~ mag_drift_pct + 0.03,
      code == "G3" ~ mag_drift_pct + 0.03,
      code == "G5" ~ mag_drift_pct + 0.05,
      code == "G4" ~ -0.02,
      code == "G2" ~ mag_drift_pct + 0.04,
      code == "G6" ~ mag_drift_pct - 0.06
    ),
    ly = case_when(
      code == "G1" ~ dir_shift_1e4 - 0.90,
      code == "G3" ~ dir_shift_1e4 + 1.15,
      code == "G5" ~ dir_shift_1e4 + 0.05,
      code == "G4" ~ 12.15,
      code == "G2" ~ dir_shift_1e4 - 1.15,
      code == "G6" ~ dir_shift_1e4 - 1.25
    )
  )

# Panel a: Relative Frobenius update with proper math expression & outlined points
p_a <- ggplot(svd_a, aes(x = rank, y = frobenius_rel_pct, colour = mode, fill = mode, shape = mode)) +
  annotate("rect", xmin = 48, xmax = 76, ymin = 0, ymax = 13.6, fill = "#FEF2F2", alpha = 0.62) +
  geom_line(linewidth = 0.78) +
  geom_point(size = 2.45, colour = COL_INK, stroke = 0.42) +
  annotate("text", x = 19, y = 10.6, label = "rsLoRA r=64:\n12.26% (6.8× LoRA/DoRA)",
           hjust = 0.5, size = 1.98, colour = COL_ORANGE, fontface = "bold", lineheight = 1.06) +
  annotate("segment", x = 35, xend = 58, y = 11.4, yend = 12.1,
           colour = COL_ORANGE, linewidth = 0.42, arrow = arrow(length = unit(3.2, "pt"))) +
  scale_colour_manual(values = PAL_MODE, name = NULL) +
  scale_fill_manual(values = PAL_MODE, name = NULL) +
  scale_shape_manual(values = c("DoRA" = 24, "LoRA" = 21, "rsLoRA" = 22), name = NULL) +
  scale_x_continuous(trans = "log2", breaks = c(4, 8, 16, 32, 64), limits = c(3.6, 76)) +
  scale_y_continuous(limits = c(0, 13.6), breaks = seq(0, 12, 3)) +
  labs(
    x = "Adaptation rank r (fixed α = 2r, η = 3×10⁻⁵)",
    y = bquote("Relative update  " * "\u2016" * Delta * W * "\u2016"[F] * " / " * "\u2016" * W[0] * "\u2016"[F] * " (%)")
  ) +
  theme(legend.position = "top")

# Panel b: Directional shift (log scale) with proper math expression & outlined points
p_b <- ggplot(svd_a, aes(x = rank, y = dir_shift_1e4, colour = mode, fill = mode, shape = mode)) +
  annotate("rect", xmin = 48, xmax = 76, ymin = 0.22, ymax = 150, fill = "#FEF2F2", alpha = 0.62) +
  geom_line(linewidth = 0.78) +
  geom_point(size = 2.45, colour = COL_INK, stroke = 0.42) +
  annotate("text", x = 17, y = 62, label = "44.7× directional shift\n(96.5 vs 2.16×10⁻⁴)",
           hjust = 0.5, size = 1.98, colour = COL_ORANGE, fontface = "bold", lineheight = 1.06) +
  annotate("segment", x = 33, xend = 58, y = 78, yend = 94,
           colour = COL_ORANGE, linewidth = 0.42, arrow = arrow(length = unit(3.2, "pt"))) +
  scale_colour_manual(values = PAL_MODE, name = NULL) +
  scale_fill_manual(values = PAL_MODE, name = NULL) +
  scale_shape_manual(values = c("DoRA" = 24, "LoRA" = 21, "rsLoRA" = 22), name = NULL) +
  scale_x_continuous(trans = "log2", breaks = c(4, 8, 16, 32, 64), limits = c(3.6, 76)) +
  scale_y_log10(limits = c(0.22, 150), breaks = c(0.3, 1, 3, 10, 30, 100)) +
  labs(
    x = "Adaptation rank r",
    y = bquote("Directional shift  " * 1 - cos(W, W[0]) * " (\u00d710\u207b\u2074, log)")
  ) +
  theme(legend.position = "top")

# Panel c: Normalized singular value spectra with shaded tail zone + wide clear linetype legend!
p_c <- ggplot(spec_df, aes(x = sv_rel_pos, y = norm_sv, colour = mode, linetype = rank_lbl)) +
  annotate("rect", xmin = 0.50, xmax = 1.00, ymin = 0, ymax = 1.04, fill = "#F1F5F9", alpha = 0.78) +
  geom_vline(xintercept = 0.5, linetype = "dotted", colour = COL_SLATE, linewidth = 0.45) +
  geom_line(linewidth = 0.76, alpha = 0.94) +
  annotate("text", x = 0.53, y = 0.88, label = "High-frequency tail\n(lower 50% singular modes)",
           hjust = 0, size = 1.95, colour = COL_SLATE, fontface = "bold", lineheight = 1.06) +
  scale_colour_manual(values = PAL_MODE, name = NULL) +
  scale_linetype_manual(values = c("r=32" = "dashed", "r=64" = "solid"), name = NULL) +
  scale_x_continuous(limits = c(0, 1.0), breaks = seq(0, 1.0, 0.25)) +
  scale_y_continuous(limits = c(0, 1.04), breaks = seq(0, 1.0, 0.25)) +
  labs(
    x = "Normalized singular value index (i / r)",
    y = bquote("Normalized singular value (" * sigma[i] * " / " * sigma[1] * ")")
  ) +
  theme(
    legend.position = "top",
    legend.box = "horizontal",
    legend.key.width = unit(16, "pt")
  )

# Panel d: WP4B decoupling proof with shaded 1x vs 5.66x regime bands & outlined symbols
p_d <- ggplot(svd_b, aes(x = mag_drift_pct, y = dir_shift_1e4, fill = mode, colour = mode, shape = step_grp)) +
  annotate("rect", xmin = -0.04, xmax = 1.15, ymin = -1.1, ymax = 2.2, fill = "#F1F5F9", alpha = 0.72) +
  annotate("rect", xmin = -0.04, xmax = 1.15, ymin = 7.0, ymax = 13.8, fill = "#EFF6FF", alpha = 0.62) +
  annotate("text", x = 1.12, y = 1.45, label = "1× matched step", hjust = 1, size = 1.85, colour = COL_SLATE, fontface = "italic") +
  annotate("text", x = 1.12, y = 13.3, label = "5.66× matched step", hjust = 1, size = 1.85, colour = COL_BLUE, fontface = "italic") +
  geom_point(size = 2.95, colour = COL_INK, stroke = 0.45) +
  geom_text(aes(x = lx, y = ly, label = pt_lbl, colour = mode), hjust = 0, size = 1.92, fontface = "bold", show.legend = FALSE) +
  annotate("segment", x = 0.17, xend = 0.77, y = 10.90, yend = 9.75,
           colour = COL_BLUE, linewidth = 0.50, linetype = "dashed", arrow = arrow(length = unit(3.6, "pt"))) +
  annotate("text", x = 0.60, y = 12.15, label = "DoRA absorbs 6.6× norm drift\nwhile tightening direction",
           hjust = 0.5, size = 1.90, colour = COL_BLUE, fontface = "bold", lineheight = 1.05) +
  scale_fill_manual(values = PAL_MODE, name = NULL) +
  scale_colour_manual(values = PAL_MODE, name = NULL) +
  scale_shape_manual(values = c("1× step" = 21, "5.66× step" = 24), name = NULL) +
  guides(fill = guide_legend(override.aes = list(shape = 21, size = 2.2)), colour = "none") +
  scale_x_continuous(limits = c(-0.04, 1.15), breaks = seq(0, 1.0, 0.2)) +
  scale_y_continuous(limits = c(-1.2, 14.0), breaks = seq(0, 12, 3)) +
  labs(x = "Column-norm magnitude drift (%)", y = "Directional cosine shift (×10⁻⁴)") +
  theme(legend.position = "top", legend.box = "horizontal")

fig7 <- wrap_plots(p_a, p_b, p_c, p_d, ncol = 2, nrow = 2) +
  plot_annotation(tag_levels = "a") &
  theme(plot.tag = element_text(size = 8.4, face = "bold", colour = COL_INK))

w_in <- 183 / 25.4; h_in <- 144 / 25.4
py_bin <- Sys.which("python3"); if (!nzchar(py_bin)) py_bin <- Sys.which("python")
if (exists("require_patchwork_panel_alignment")) require_patchwork_panel_alignment(
  plot = fig7, manifest_path = "figures/fig7_wp4c_svd_mechanics.alignment-layout.json",
  report_path = "figures/fig7_wp4c_svd_mechanics.alignment.json", overlay_svg = "figures/fig7_wp4c_svd_mechanics.alignment.svg",
  width_in = w_in, height_in = h_in, panel_ids = c("a", "b", "c", "d"),
  audit_script = "scripts/audit_panel_alignment.py", python = py_bin,
  tolerance_pt = 1.5, gutter_tolerance_pt = 1.5, strict = TRUE
)
svglite::svglite("figures/fig7_wp4c_svd_mechanics.svg", width = w_in, height = h_in); print(fig7); dev.off()
grDevices::cairo_pdf("figures/fig7_wp4c_svd_mechanics.pdf", width = w_in, height = h_in, family = "Helvetica"); print(fig7); dev.off()
ragg::agg_png("figures/fig7_wp4c_svd_mechanics.png", width = w_in, height = h_in, units = "in", res = 600); print(fig7); dev.off()
cat("EXPORTED_R_FIG: fig7_wp4c_svd_mechanics (183 x 144 mm @ 600 DPI)\n")
