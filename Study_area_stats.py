#!/usr/bin/env python
# coding: utf-8
"""
Study area summary table: area (km²), centroid coordinates, and elevation statistics.

For each study area, reports the polygon area, the polygon centroid, and the
elevation range and mean from the clipped 1 m DEM ({area}_DEM_clip.tif) produced
by Variable_calculation.py. Writes study_area_stats.csv to paths.outputs_1m,
e.g. for the thesis' study-area table.

Notes:
  - The DEM is derived from the DSM tiles (resampled to the target resolution), so
    elevations include any surface features the DSM captures, not only bare-ground height.
  - Respects study_areas.exclude_indices and study_areas.only from config.yaml.
  - An area whose DEM_clip.tif doesn't exist yet is still listed (area and coordinates),
    with "n/a" for the elevation columns.

Requires: geopandas, rasterio, PyYAML
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio

from config_utils import load_config

cfg = load_config()
os.chdir(cfg.paths.base_dir)
print(os.getcwd())

# ── SETTINGS ──────────────────────────────────────────────────────────────────
AREA_CRS  = "EPSG:3006"   # metric CRS used for the area calculation (SWEREF99 TM)
COORD_CRS = "EPSG:4326"   # CRS of the reported centroid (WGS84 lon/lat); use "EPSG:3006" for SWEREF99 TM metres
# The outlines shapefile uses ASCII area names; restore the Swedish characters for the table.
# Names not listed here are shown with underscores replaced by spaces.
DISPLAY_NAMES = {
    "Karsa": "Kårsa",
    "Parte": "Pårte",
    "Storglaciaren": "Storglaciären",
    "Unna_Raita": "Unna Räita",
}
# ─────────────────────────────────────────────────────────────────────────────

study_areas = gpd.read_file(cfg.paths.outlines_shp)
study_areas = study_areas.drop(index=cfg.study_areas.exclude_indices)
if cfg.study_areas.only:
    study_areas = study_areas[study_areas["Glacier_na"].isin(cfg.study_areas.only)]

# Area and centroid are computed in the metric CRS, then the centroid is
# converted to the CRS used for reporting
areas_proj = study_areas.to_crs(AREA_CRS)
centroids = areas_proj.geometry.centroid.to_crs(COORD_CRS)

rows = []

for name, area_km2, cx, cy in zip(study_areas["Glacier_na"],
                                  areas_proj.geometry.area / 1_000_000,
                                  centroids.x, centroids.y):
    row = {
        "Area":           DISPLAY_NAMES.get(name, name.replace("_", " ")),
        "Area (km²)":     round(area_km2, 2),
        "Coordinates":    f"{cx:.3f}E, {cy:.3f}N",
        "Elev range (m)": "n/a",
        "Mean elev (m)":  "n/a",
    }

    # ── Elevation stats from the clipped DEM ──────────────────────────────────
    dem_path = Path(cfg.paths.outputs_1m) / name / "Geodiversity" / f"{name}_DEM_clip.tif"
    summary = f"  {name}: {area_km2:.2f} km², {cx:.3f}E, {cy:.3f}N"

    if dem_path.exists():
        with rasterio.open(dem_path) as src:
            arr = src.read(1).astype(float)
            nodata = src.nodata
        if nodata is not None:
            arr[arr == nodata] = np.nan
        elev = arr[~np.isnan(arr)]

        if elev.size:
            row["Elev range (m)"] = f"{int(round(elev.min()))}–{int(round(elev.max()))}"
            row["Mean elev (m)"] = int(round(elev.mean()))
            summary += (f", {elev.min():.0f} – {elev.max():.0f} m "
                        f"(mean {elev.mean():.0f} m)")
        else:
            summary += " — DEM has no valid pixels"
    else:
        summary += f" — {dem_path} not found (run Variable_calculation.py first)"

    rows.append(row)
    print(summary)

# ── Save to CSV ───────────────────────────────────────────────────────────────
df = pd.DataFrame(rows)
out_path = Path(cfg.paths.outputs_1m) / "study_area_stats.csv"
df.to_csv(out_path, index=False, encoding="utf-8-sig")

print(f"\nSaved to {out_path}")
print(df.to_string(index=False))
