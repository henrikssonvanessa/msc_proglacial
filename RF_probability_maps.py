#!/usr/bin/env python
# coding: utf-8
"""
Step 6b — Vegetation probability maps from the terrain Random Forest, at 1 m or 20 m
(set RESOLUTION and AREA in the CONFIG block below).

Uses the same samples, features, spatial blocks and Random Forest settings as
RF_block_test_auc.py, but instead of scoring the model it predicts a vegetation
probability for every cell of the study area. Three rasters per area:

  {area}_rf_probability.tif      Probability of vegetation (0-1) from one model fitted
                                 on all samples. Shows what the terrain predicts, but
                                 the model has seen the samples in every block, so
                                 it looks better than it really generalizes.
  {area}_rf_probability_oof.tif  Out-of-fold probability (0-1). Each cell is predicted
                                 by the block-CV fold model whose test set contains the
                                 cell's spatial block, i.e. a model that never saw that
                                 block — the same models behind the block-CV AUC. Cells in
                                 blocks without any sample points were not seen by any
                                 fold model, so they get the mean of all fold models.
  {area}_rf_residual_oof.tif     Observed vegetation (1 = vegetated, 0 = not; the same
                                 raster the samples were drawn from) minus the
                                 out-of-fold probability, -1 to 1. Positive = vegetation
                                 where the terrain says it is unlikely, negative = bare
                                 ground where the terrain says it is likely; close to 0 =
                                 terrain explains the pattern.

The probabilities are relative, not absolute: the samples are balanced 50/50, so 0.5
is neutral and the values do not equal the real chance of vegetation. A cell outside
the range of the training samples (e.g. very high elevation) is extrapolated and
should be read with caution.

Outputs go to {outputs}/{area}/Probability_maps/ — deliberately NOT the Geodiversity
folder, because the sampling scripts treat every .tif in that folder as a predictor.
The script also prints the pooled out-of-fold AUC over the sample points and checks
that the rasters reproduce the values stored in the sample shapefile (this catches
changed toggles or a stale sample file).

Requires the same inputs as RF_block_test_auc.py (re-run the sampling if you changed
features.use_tri / use_swi / use_snow) plus the terrain rasters in the Geodiversity folder.

Requires: scikit-learn, rasterio, geopandas, pandas, numpy, PyYAML
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import rasterio.windows
from rasterio.transform import rowcol
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

from config_utils import load_config, resolve_path

cfg = load_config()
os.chdir(cfg.paths.base_dir)
print(os.getcwd())

# ── CONFIG ────────────────────────────────────────────────────────────────────
AREA       = "Isfall"   # Glacier_na of the study area to map; None = every area selected in config.yaml
RESOLUTION = 1          # 1 or 20 — which resolution's samples and rasters to use
if RESOLUTION not in (1, 20):
    raise ValueError("RESOLUTION must be 1 or 20")
OUTPUTS_DIR = cfg.paths.outputs_1m if RESOLUTION == 1 else cfg.paths.outputs_20m
BLOCK_SIZE = (cfg.cross_validation.block_size_1m if RESOLUTION == 1
              else cfg.cross_validation.block_size_20m)
N_FOLDS    = cfg.cross_validation.block_cv_folds
RF_PARAMS  = dict(n_estimators=cfg.random_forest.terrain_classifier.n_estimators,
                  random_state=cfg.random_state, n_jobs=-1)
CHUNK_CELLS = 500_000    # cells predicted at a time, to keep memory down at 1 m
NODATA_OUT  = cfg.nodata_value
# ─────────────────────────────────────────────────────────────────────────────

# ── Sample shapefile column mapping ───────────────────────────────────────────
# Same as RF_block_test_auc.py — keep the two in sync (see the comments there).
OPTIONAL_FEATURE_COLS = []
if cfg.features.use_tri:
    OPTIONAL_FEATURE_COLS.append('TRI')
if cfg.features.use_swi:
    OPTIONAL_FEATURE_COLS.append('SWI')

if RESOLUTION == 1:
    BASE_FEATURE_COLS = ['Aspect_cos', 'Aspect_sin', 'Curvature', 'Elevation',
                         'Distance', 'Hillshade', 'Landforms', 'Slope']
    ALL_SAMPLE_COLS = BASE_FEATURE_COLS + OPTIONAL_FEATURE_COLS + ['Vegetation']
else:
    if cfg.features.use_snow:
        OPTIONAL_FEATURE_COLS.append('Snow_cover')
    BASE_FEATURE_COLS = ['Aspect_cos', 'Aspect_sin', 'Curvature', 'Elevation',
                         'Distance', 'Hillshade', 'Landforms', 'Vegetation', 'Slope']
    ALL_SAMPLE_COLS = BASE_FEATURE_COLS + OPTIONAL_FEATURE_COLS
new_names = {
    (f"v_raster_{i}" if i < 10 else f"v_raste_{i}"): name
    for i, name in enumerate(ALL_SAMPLE_COLS, start=1)
}

# Model features, in the same order as RF_block_test_auc.py
feature_cols = ['Distance', 'Aspect_sin', 'Elevation', 'Curvature', 'Aspect_cos']
if cfg.features.use_landforms:
    feature_cols.insert(0, 'Landforms')
if cfg.features.use_hillshade:
    feature_cols.append('Hillshade')
if cfg.features.use_slope:
    feature_cols.append('Slope')
feature_cols += OPTIONAL_FEATURE_COLS

SNOW_FILE_LOOKUP = vars(cfg.snow_file_lookup)

study_areas = gpd.read_file(cfg.paths.outlines_shp)
study_areas = study_areas.drop(index=cfg.study_areas.exclude_indices)
if cfg.study_areas.only:
    study_areas = study_areas[study_areas["Glacier_na"].isin(cfg.study_areas.only)]
if AREA:
    study_areas = study_areas[study_areas["Glacier_na"] == AREA]
    if study_areas.empty:
        raise ValueError(f"AREA '{AREA}' is not among the study areas selected in config.yaml")


def feature_raster_path(feature, area_name, geodiv_dir):
    """Path of the raster that holds one model feature (the file the sampling script sampled)."""
    if feature == 'Elevation':
        return geodiv_dir / (f"{area_name}_DEM.tif" if RESOLUTION == 1 else f"{area_name}_DEM_20m.tif")
    if feature in ('TRI', 'SWI'):
        pattern = getattr(cfg.geodiversity, f"{feature.lower()}_filename_{RESOLUTION}m")
        tri_swi_dir = cfg.paths.tri_swi_1m_dir if RESOLUTION == 1 else cfg.paths.tri_swi_20m_dir
        return Path(resolve_path(cfg, tri_swi_dir)) / pattern.format(area=area_name)
    if feature == 'Snow_cover':
        return Path(resolve_path(cfg, cfg.paths.snow_cover_dir)) / SNOW_FILE_LOOKUP[area_name]
    return geodiv_dir / f"{area_name}_{feature.lower()}.tif"   # distance, slope, aspect_sin, ...


def read_on_grid(path, grid):
    """Band 1 of a raster on the reference grid (nearest neighbour), float32, NaN where there is no data."""
    # Plain index lookup instead of rasterio.warp, which does not load in the ArcGIS Pro environment.
    # All rasters share one CRS (the project CRS), so only the cell positions have to be matched.
    t = grid['transform']
    cx = t.c + (np.arange(grid['width']) + 0.5) * t.a
    cy = t.f + (np.arange(grid['height']) + 0.5) * t.e
    out = np.full((grid['height'], grid['width']), np.nan, dtype=np.float32)
    with rasterio.open(path) as src:
        s = src.transform
        src_cols = np.floor((cx - s.c) / s.a).astype(int)
        src_rows = np.floor((cy - s.f) / s.e).astype(int)
        col_ok = (src_cols >= 0) & (src_cols < src.width)
        row_ok = (src_rows >= 0) & (src_rows < src.height)
        if col_ok.any() and row_ok.any():
            r0, r1 = src_rows[row_ok].min(), src_rows[row_ok].max() + 1
            c0, c1 = src_cols[col_ok].min(), src_cols[col_ok].max() + 1
            data = src.read(1, window=rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)).astype(np.float32)
            if src.nodata is not None and np.isfinite(src.nodata):
                data[data == src.nodata] = np.nan
            out[np.ix_(row_ok, col_ok)] = data[np.ix_(src_rows[row_ok] - r0, src_cols[col_ok] - c0)]
    out[(out == NODATA_OUT) | (out < -1e30)] = np.nan
    return out


def proba_veg(model, x):
    """Probability of class 1 (vegetation) from a fitted forest."""
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(len(x), dtype=np.float32)
    return model.predict_proba(x)[:, classes.index(1)].astype(np.float32)


def write_raster(path, array, grid):
    data = np.where(np.isfinite(array), array, NODATA_OUT).astype(np.float32)
    with rasterio.open(path, "w", driver="GTiff", height=grid['height'], width=grid['width'],
                       count=1, dtype="float32", crs=grid['crs'], transform=grid['transform'],
                       nodata=NODATA_OUT, compress="lzw") as dst:
        dst.write(data, 1)
    print(f"  Saved {Path(path).name}")


def run_area(area_name):
    geodiv_dir = Path(OUTPUTS_DIR) / area_name / "Geodiversity"
    out_dir = Path(OUTPUTS_DIR) / area_name / "Probability_maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*60}\nProcessing {area_name} ({RESOLUTION} m)\n{'='*60}")
    print(f"Features: {', '.join(feature_cols)}")

    # ── Training data and spatial blocks (as in RF_block_test_auc.py) ─────────
    gdf = gpd.read_file(geodiv_dir / f"{area_name}_samples.shp")
    gdf = gdf.replace(cfg.nodata_value, np.nan).dropna().rename(columns=new_names)
    x = gdf[feature_cols]
    y = gdf['Vegetation'].replace({1: 1, 2: 0}).astype(int)
    print(f"Samples: {len(gdf)}")

    coords = np.array([(g.x, g.y) for g in gdf.geometry])
    raw_block_ids = (np.floor(coords[:, 0] / BLOCK_SIZE).astype(np.int64) * 10_000_000
                     + np.floor(coords[:, 1] / BLOCK_SIZE).astype(np.int64))
    block_uniq, block_ids = np.unique(raw_block_ids, return_inverse=True)
    n_blocks = len(block_uniq)
    n_folds = min(N_FOLDS, n_blocks)
    print(f"Spatial blocks ({BLOCK_SIZE} m): {n_blocks}, folds: {n_folds}")
    if n_blocks < 10:
        print("  ⚠ Few spatial blocks — the out-of-fold map and residuals are very uncertain here.")

    # ── Fold models (same folds and settings as the block CV) and the full model ──
    fold_models, fold_of_block = [], np.full(n_blocks, -1)
    oof_samples = np.full(len(x), np.nan, dtype=np.float32)
    for k, (train_idx, test_idx) in enumerate(GroupKFold(n_splits=n_folds).split(x, y, groups=block_ids)):
        model = RandomForestClassifier(**RF_PARAMS).fit(x.iloc[train_idx], y.iloc[train_idx])
        fold_models.append(model)
        fold_of_block[np.unique(block_ids[test_idx])] = k
        oof_samples[test_idx] = proba_veg(model, x.iloc[test_idx])
    rf_full = RandomForestClassifier(**RF_PARAMS).fit(x, y)

    if y.nunique() == 2:
        print(f"Pooled out-of-fold AUC over the sample points: {roc_auc_score(y, oof_samples):.3f} "
              f"(not identical to the mean of the per-fold AUCs in metrics_block_cv.csv)")

    # ── Feature stack on the grid of the slope raster ─────────────────────────
    with rasterio.open(geodiv_dir / f"{area_name}_slope.tif") as ref:
        grid = dict(height=ref.height, width=ref.width, transform=ref.transform, crs=ref.crs)
    height, width, transform = grid['height'], grid['width'], grid['transform']
    print(f"Grid: {height} x {width} cells ({height * width:,})")

    stack = np.stack([read_on_grid(feature_raster_path(f, area_name, geodiv_dir), grid)
                      for f in feature_cols])
    valid = np.all(np.isfinite(stack), axis=0)
    print(f"Cells with all features valid: {valid.sum():,}")

    # Check: the rasters should reproduce the values the sampling stored in the shapefile
    rows, cols = rowcol(transform, coords[:, 0], coords[:, 1])
    rows, cols = np.asarray(rows), np.asarray(cols)
    inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    raster_vals = np.full(x.shape, np.nan)
    raster_vals[inside] = stack[:, rows[inside], cols[inside]].T
    comparable = np.isfinite(raster_vals).all(axis=1)
    mismatch = ~np.isclose(raster_vals[comparable], x.to_numpy()[comparable], rtol=1e-3, atol=1e-3).all(axis=1)
    print(f"Sample check: {comparable.sum()} of {len(x)} points could be compared with the rasters, "
          f"{mismatch.sum()} differ.")
    if comparable.sum() == 0 or mismatch.mean() > 0.01:
        print("  ⚠ The rasters do not match the sample file — check the feature toggles in "
              "config.yaml and re-run the sampling script before trusting these maps.")

    # ── Predict every valid cell, in chunks ───────────────────────────────────
    flat_stack = stack.reshape(len(feature_cols), -1)
    flat_idx = np.flatnonzero(valid.ravel())
    p_full = np.full(height * width, np.nan, dtype=np.float32)
    p_oof = np.full(height * width, np.nan, dtype=np.float32)
    n_unsampled = 0

    for start in range(0, len(flat_idx), CHUNK_CELLS):
        idx = flat_idx[start:start + CHUNK_CELLS]
        xc = pd.DataFrame(flat_stack[:, idx].T, columns=feature_cols)
        p_full[idx] = proba_veg(rf_full, xc)

        # which block each cell is in -> which fold held that block out
        r, c = idx // width, idx % width
        cx = transform.c + (c + 0.5) * transform.a
        cy = transform.f + (r + 0.5) * transform.e
        raw = (np.floor(cx / BLOCK_SIZE).astype(np.int64) * 10_000_000
               + np.floor(cy / BLOCK_SIZE).astype(np.int64))
        pos = np.minimum(np.searchsorted(block_uniq, raw), n_blocks - 1)
        fold = np.where(block_uniq[pos] == raw, fold_of_block[pos], -1)

        for k, model in enumerate(fold_models):
            sel = fold == k
            if sel.any():
                p_oof[idx[sel]] = proba_veg(model, xc[sel])
        sel = fold == -1                       # block without samples: no fold model saw it
        if sel.any():
            n_unsampled += int(sel.sum())
            p_oof[idx[sel]] = np.mean([proba_veg(m, xc[sel]) for m in fold_models], axis=0)

    p_full = p_full.reshape(height, width)
    p_oof = p_oof.reshape(height, width)
    print(f"Cells in blocks without sample points (mean of all fold models): "
          f"{n_unsampled:,} ({n_unsampled / max(1, len(flat_idx)):.1%})")

    # ── Residual: observed vegetation minus out-of-fold probability ───────────
    veg_name = f"{area_name}_predicted_vegetation_{RESOLUTION}m.tif"
    observed_raw = read_on_grid(geodiv_dir / veg_name, grid)       # 1 = vegetation, 2 = non-vegetation
    observed = np.where(observed_raw == 1, 1.0, np.where(observed_raw == 2, 0.0, np.nan)).astype(np.float32)
    residual = observed - p_oof

    print(f"\nMean probability: {np.nanmean(p_full):.3f} (full model), {np.nanmean(p_oof):.3f} (out-of-fold); "
          f"mean absolute residual: {np.nanmean(np.abs(residual)):.3f}")

    write_raster(out_dir / f"{area_name}_rf_probability.tif", p_full, grid)
    write_raster(out_dir / f"{area_name}_rf_probability_oof.tif", p_oof, grid)
    write_raster(out_dir / f"{area_name}_rf_residual_oof.tif", residual, grid)
    print(f"Rasters saved in {out_dir}")


for area in study_areas.itertuples():
    run_area(area.Glacier_na)
