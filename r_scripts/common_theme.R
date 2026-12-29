# ==============================================================================
# Shared Nature/Science ggplot2 Theme, Unified Palette & Alignment Export Helper
# ==============================================================================
suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(dplyr)
  library(tidyr)
  library(scales)
  library(ggrepel)
  library(readr)
  library(stringr)
  library(forcats)
  library(svglite)
  library(ragg)
})

# Source backend-neutral panel alignment gate
if (file.exists("scripts/panel_alignment.R")) source("scripts/panel_alignment.R")

# Unified Nature/Okabe-Ito color palette across ALL figures
PAL_MODE <- c(
  "DoRA"      = "#0072B2",
  "LoRA"      = "#009E73",
  "rsLoRA"    = "#D55E00",
  "Zero-Shot" = "#64748B"
)

PAL_OPT <- c(
  "Random Search" = "#64748B",
  "Standard GP-EI"= "#56B4E9",
  "SAEDE-EP"      = "#1B4F72",
  "Optuna TPE"    = "#E69F00"
)

COL_NAVY   <- "#1B4F72"
COL_TEAL   <- "#009E73"
COL_BLUE   <- "#0072B2"
COL_ORANGE <- "#D55E00"
COL_AMBER  <- "#E69F00"
COL_RED    <- "#B91C1C"
COL_SLATE  <- "#475569"
COL_GREY   <- "#94A3B8"

theme_pub_nature <- function(base_size = 7.0, base_family = "sans") {
  theme_classic(base_size = base_size, base_family = base_family) +
    theme(
      plot.background   = element_rect(fill = "white", colour = NA),
      panel.background  = element_rect(fill = "white", colour = NA),
      axis.line         = element_line(linewidth = 0.40, colour = "#1E293B"),
      axis.ticks        = element_line(linewidth = 0.35, colour = "#1E293B"),
      axis.ticks.length = unit(2.2, "pt"),
      axis.title        = element_text(size = base_size, colour = "#1E293B", face = "plain"),
      axis.text         = element_text(size = base_size - 0.6, colour = "#1E293B"),
      legend.title      = element_text(size = base_size - 0.4, face = "bold", colour = "#1E293B"),
      legend.text       = element_text(size = base_size - 0.8, colour = "#1E293B"),
      legend.key.size   = unit(8, "pt"),
      legend.background = element_rect(fill = "transparent", colour = NA),
      legend.box.background = element_rect(fill = "transparent", colour = NA),
      strip.background  = element_rect(fill = "#F1F5F9", colour = NA),
      strip.text        = element_text(size = base_size - 0.2, face = "bold", colour = "#1E293B"),
      plot.title        = element_text(size = base_size + 0.3, face = "bold", colour = "#1E293B", hjust = 0, margin = margin(b = 3)),
      plot.margin       = margin(4, 6, 4, 4, unit = "pt"),
      panel.grid.major  = element_line(linewidth = 0.20, colour = "#E2E8F0", linetype = "dotted"),
      panel.grid.minor  = element_blank()
    )
}

theme_set(theme_pub_nature())

save_pub_figure <- function(plot_obj, out_stem, width_mm = 183, height_mm = 132,
                            dpi = 600, panel_ids = c("a", "b", "c", "d"),
                            row_groups = NULL, column_groups = NULL,
                            exemptions = list()) {
  w_in <- width_mm / 25.4
  h_in <- height_mm / 25.4
  dir.create(dirname(out_stem), recursive = TRUE, showWarnings = FALSE)

  py_bin <- Sys.which("python3")
  if (!nzchar(py_bin)) py_bin <- Sys.which("python")

  if (inherits(plot_obj, "patchwork")) {
    if (exists("require_patchwork_panel_alignment")) require_patchwork_panel_alignment(
      plot = plot_obj,
      manifest_path = paste0(out_stem, ".alignment-layout.json"),
      report_path   = paste0(out_stem, ".alignment.json"),
      overlay_svg   = paste0(out_stem, ".alignment.svg"),
      width_in      = w_in,
      height_in     = h_in,
      panel_ids     = panel_ids,
      row_groups    = row_groups,
      column_groups = column_groups,
      exemptions    = exemptions,
      audit_script  = "scripts/audit_panel_alignment.py",
      python        = py_bin,
      tolerance_pt  = 1.5,
      gutter_tolerance_pt = 1.5,
      strict        = TRUE
    )
  }

  svglite::svglite(paste0(out_stem, ".svg"), width = w_in, height = h_in)
  print(plot_obj)
  dev.off()

  grDevices::cairo_pdf(paste0(out_stem, ".pdf"), width = w_in, height = h_in, family = "sans")
  print(plot_obj)
  dev.off()

  ragg::agg_png(paste0(out_stem, ".png"), width = w_in, height = h_in, units = "in", res = dpi)
  print(plot_obj)
  dev.off()

  cat(sprintf("EXPORTED_R_FIG: %s (%.1f x %.1f mm @ %d DPI)\n", out_stem, width_mm, height_mm, dpi))
}
