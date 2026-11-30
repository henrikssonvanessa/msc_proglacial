#!/usr/bin/env python
# coding: utf-8
"""
Hypsometric curves for all study areas (1 m DEMs).

One figure, saved as {paths.outputs_1m}/Figures/hypsometric_curves.png:

  Normalised hypsometric curve of each proglacial area, one panel per study area: the
  share of the area that lies above each elevation, with elevation scaled 0-1 over the
  area's own elevation range. Each panel also gives the Jiskoot hypsometric index (HI)
  and its class:
    HI = (h_max - h_median) / (h_median - h_min); if 0 < HI < 1, HI = -1 / HI
    < -1.5 very top-heavy | -1.5 to -1.2 top-heavy | -1.2 to 1.2 equidimensional |
    1.2 to 1.5 bottom-heavy | > 1.5 very bottom-heavy

Elevations come from the 1 m DEMs of Variable_calculation.py: {area}_DEM_clip.tif (clipped
to the proglacial area). The DEM is derived from DSM tiles, so the elevations include
any surface features the DSM captures. Glaciers are not included, because the DSM tiles
do not cover the full extent of the glaciers.

Areas are selected as in the other scripts (study_areas.exclude_indices / only in config.yaml).

Requires: rasterio, geopandas, numpy, matplotlib, PyYAML
"""

import os
from pathlib import Path

import numpy as np
import geopandas as gpd
import rasterio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config_utils import load_config

cfg = load_config()
os.chdir(cfg.paths.base_dir)
print(os.getcwd())

# ── CONFIG ────────────────────────────────────────────────────────────────────
N_PERCENTILES   = 500   # points on each hypsometric curve
N_COLS          = 3     # subplot columns in the grid figure
DISPLAY_NAMES  = vars(cfg.display_names)   # area names with Swedish characters, for titles
# ─────────────────────────────────────────────────────────────────────────────

study_areas = gpd.read_file(cfg.paths.outlines_shp)
study_areas = study_areas.drop(index=cfg.study_areas.exclude_indices)
if cfg.study_areas.only:
    study_areas = study_areas[study_areas["Glacier_na"].isin(cfg.study_areas.only)]

fig_folder = Path(cfg.paths.outputs_1m) / "Figures"
fig_folder.mkdir(parents=True, exist_ok=True)


def area_label(name):
    return DISPLAY_NAMES.get(name, name.replace("_", " "))

area_names = sorted(study_areas["Glacier_na"], key=area_label)


def dem_path(area_name):
    return Path(cfg.paths.outputs_1m) / area_name / "Geodiversity" / f"{area_name}_DEM_clip.tif"


def valid_elevations(path):
    """Valid elevation values of a DEM as a 1D array."""
    with rasterio.open(path) as src:
        arr = src.read(1).astype(float)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
    arr[np.abs(arr) > 1e30] = np.nan                 # float-max NoData values
    return arr[~np.isnan(arr)]


def jiskoot_hi(elev):
    """Jiskoot hypsometric index and its class."""
    h_max, h_min, h_med = elev.max(), elev.min(), np.median(elev)
    if h_med == h_min:
        return np.nan, "n/a"
    hi = (h_max - h_med) / (h_med - h_min)
    if 0 < hi < 1:
        hi = -1 / hi

    if hi < -1.5:
        category = "Very top-heavy"
    elif hi < -1.2:
        category = "Top-heavy"
    elif hi <= 1.2:
        category = "Equidimensional"
    elif hi <= 1.5:
        category = "Bottom-heavy"
    else:
        category = "Very bottom-heavy"
    return round(hi, 3), category


def hypsometric_curve(elev):
    """Share of the area above each elevation, with elevation normalised to 0-1."""
    percentiles = np.linspace(0, 100, N_PERCENTILES)
    elev_norm = (np.percentile(elev, percentiles) - elev.min()) / (elev.max() - elev.min())
    return 100 - percentiles, elev_norm


def grid_axes(n_panels):
    n_rows = int(np.ceil(n_panels / N_COLS))
    fig, axes = plt.subplots(n_rows, N_COLS, figsize=(5 * N_COLS, 4 * n_rows), squeeze=False)
    axes_flat = axes.flatten()
    for ax in axes_flat[n_panels:]:
        ax.set_visible(False)
    return fig, axes_flat


# ── Hypsometric curves of the proglacial areas ───────────────────────────────


def plot_hypsometry():
    results = {}   # area -> proglacial elevations
    for area_name in area_names:
        if not dem_path(area_name).exists():
            print(f"  ⚠ {area_name}: {dem_path(area_name).name} not found — skipping")
            continue
        elev = valid_elevations(dem_path(area_name))
        if elev.size == 0:
            print(f"  ⚠ {area_name}: DEM has no valid pixels — skipping")
            continue
        results[area_name] = elev

    if not results:
        print("No hypsometric curves to plot.")
        return

    fig, axes = grid_axes(len(results))
    for i, (ax, (area_name, elev)) in enumerate(zip(axes, results.items())):
        pct, norm = hypsometric_curve(elev)
        hi, category = jiskoot_hi(elev)
        ax.plot(pct, norm, color='steelblue', linewidth=2.0)
        ax.fill_betweenx(norm, pct, alpha=0.15, color='steelblue')
        print(f"  {area_name}: HI = {hi} ({category}), {elev.min():.0f} – {elev.max():.0f} m")

        annotation = '\n'.join([f"HI = {hi} ({category})",
                                f"Elev: {elev.min():.0f} – {elev.max():.0f} m"])
        ax.text(0.97, 0.97, annotation,
                transform=ax.transAxes, fontsize=15, va='top', ha='right',
                bbox=dict(facecolor='white', edgecolor='grey', alpha=0.8, boxstyle='round,pad=0.3'))

        ax.set_title(area_label(area_name), fontsize=17, fontweight='bold')
        if i % N_COLS == 0:
            ax.set_ylabel("Normalized elevation (0–1)", fontsize=17)
        if i + N_COLS >= len(results):
            ax.set_xlabel("Area above elevation (%)", fontsize=17)
        ax.tick_params(labelsize=11)
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle='--', alpha=0.4)

    plt.suptitle("Hypsometric Curves — Proglacial Areas (Jiskoot HI)",
                 fontsize=21, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(fig_folder / "hypsometric_curves.png", bbox_inches='tight', dpi=150)
    plt.close()
    print("Hypsometric curves saved.")


plot_hypsometry()
