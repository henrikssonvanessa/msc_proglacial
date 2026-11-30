#!/usr/bin/env python
# coding: utf-8
"""
Study area summary table: area (km²), centroid coordinates, elevation statistics, and
glacier area / ice thickness / ice volume.

For each study area, reports the polygon area, the polygon centroid, and the
elevation range and mean from the clipped 1 m DEM ({area}_DEM_clip.tif) produced
by Variable_calculation.py. Also reports, for the whole glacier that feeds the area,
the glacier area and the mean and maximum ice thickness and the ice volume from the
modelled ice-thickness raster (paths.ice_thickness_tif). Writes study_area_stats.csv
to paths.outputs_1m, e.g. for the thesis' study-area table.

Notes:
  - The DEM is derived from the DSM tiles (resampled to the target resolution), so
    elevations include any surface features the DSM captures, not only bare-ground height.
  - Respects study_areas.exclude_indices and study_areas.only from config.yaml.
  - An area whose DEM_clip.tif doesn't exist yet is still listed (area and coordinates),
    with "n/a" for the elevation columns.
  - Glacier: the 08 outline (paths.glacier_outlines_08) that overlaps the area's polygon in
    paths.glacier_shp the most. paths.glacier_shp covers only the part of the glacier next
    to the foreland, so the glacier area here is the whole 08 glacier, not that polygon.
  - Ice thickness: cells of the 100 m ice-thickness raster whose centre lies inside the 08
    outline. Volume (million m³, i.e. 10⁻³ km³) = sum of thickness x cell area. The raster was modelled for a different
    outline, so it can cover only part of the 08 outline (the covered share is printed, with
    a warning below MIN_ICE_COVERAGE) and the volume is then underestimated. Areas listed in
    SKIP_ICE_AREAS (Helags, Ballinriehppe) are left as "n/a" because their outlines do not
    match the raster; so is any glacier with no thickness cells inside its outline.

Requires: geopandas, rasterio, PyYAML
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask as rio_mask
from shapely.geometry import mapping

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
MIN_ICE_COVERAGE = 0.8    # warn if less of the 08 glacier outline than this has ice-thickness cells
# Areas whose 08 outline does not match the ice-thickness raster (no or partial coverage):
# glacier area, thickness and volume are left as "n/a".
SKIP_ICE_AREAS = ["Helags", "Ballinriehppe_II", "Ballinriehppe_III"]
# ─────────────────────────────────────────────────────────────────────────────

study_areas = gpd.read_file(cfg.paths.outlines_shp)
study_areas = study_areas.drop(index=cfg.study_areas.exclude_indices)
if cfg.study_areas.only:
    study_areas = study_areas[study_areas["Glacier_na"].isin(cfg.study_areas.only)]

# Glacier outlines: the 08 glaciers, and the glacier polygons used to pick each area's glacier
glaciers_08 = gpd.read_file(cfg.paths.glacier_outlines_08)
glaciers_08["geometry"] = glaciers_08.geometry.force_2d().make_valid()
glacier_polys = gpd.read_file(cfg.paths.glacier_shp)
glacier_polys["geometry"] = glacier_polys.geometry.make_valid()
ice_src = rasterio.open(cfg.paths.ice_thickness_tif)
ice_cell_area = abs(ice_src.res[0] * ice_src.res[1])


def glacier_ice_stats(area_name):
    """
    Whole-glacier area (km²), mean and max ice thickness (m) and ice volume (10⁶ m³) for a study
    area, from the 08 outline that overlaps its glacier polygon most. Returns None if there is
    no glacier or no thickness cells inside the outline; prints the covered share of the outline.
    """
    poly = glacier_polys[glacier_polys["Glacier_na"] == area_name]
    if poly.empty:
        return None
    geom = poly.dissolve().geometry.iloc[0]
    overlap = glaciers_08.geometry.intersection(geom).area
    if overlap.max() == 0:
        return None
    outline = glaciers_08.loc[overlap.idxmax()]
    outline_geom = gpd.GeoSeries([outline.geometry], crs=glaciers_08.crs).to_crs(ice_src.crs).iloc[0]
    try:
        thickness = rio_mask(ice_src, [mapping(outline_geom)], crop=True, filled=False)[0][0].compressed()
    except ValueError:                           # outline outside the raster
        thickness = np.array([])
    thickness = thickness[np.isfinite(thickness)]
    glacier_km2 = outline.geometry.area / 1_000_000
    if thickness.size == 0:
        print(f"  ⚠ {area_name}: no ice-thickness cells inside its 08 outline ({outline['Name']})")
        return {"area": glacier_km2}
    coverage = thickness.size * ice_cell_area / outline.geometry.area
    if coverage < MIN_ICE_COVERAGE:
        print(f"  ⚠ {area_name}: ice thickness covers only {coverage:.0%} of the 08 outline — volume underestimated")
    return {"area": glacier_km2, "mean": thickness.mean(), "max": thickness.max(),
            "volume": thickness.sum() * ice_cell_area / 1e6, "coverage": coverage}   # million m³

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
        "Glacier area (km²)":      "n/a",
        "Mean ice thickness (m)":  "n/a",
        "Max ice thickness (m)":   "n/a",
        "Ice volume (10⁶ m³)":     "n/a",
    }

    # ── Glacier area, ice thickness and volume ────────────────────────────────
    ice = None if name in SKIP_ICE_AREAS else glacier_ice_stats(name)
    if ice is not None:
        row["Glacier area (km²)"] = round(ice["area"], 2)
        if "mean" in ice:
            row["Mean ice thickness (m)"] = int(round(ice["mean"]))
            row["Max ice thickness (m)"] = int(round(ice["max"]))
            row["Ice volume (10⁶ m³)"] = round(float(ice["volume"]), 1)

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
