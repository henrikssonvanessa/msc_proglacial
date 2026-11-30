# MSc Thesis: Vegetation Mapping and Geodiversity in Swedish Proglacial Areas

This repository contains the Python code developed for Vanessa Henriksson's MSc thesis, which investigates the distribution of vegetation and geodiversity across selected proglacial areas in Sweden.

## Overview

The project combines high-resolution orthophotos and DSM-derived terrain data to:

1. Map binary vegetation cover (vegetation / non-vegetation) using Random Forest classification
2. Analyse the relationship between geodiversity and vegetation distribution using Random Forest classification
3. Compute terrain-based geodiversity indices

Analyses are carried out at two spatial resolutions: **1 m** (terrain derived from the DSM resampled to 1 m) and **20 m** (terrain resampled directly from the native DSM to 20 m, with the vegetation map aggregated from the 0.4 m orthophoto classification).

## Study Areas

16 proglacial areas in northern Sweden: Kårsa, Suottas, Vartas, Mikka, Ruotes, Pårte, Storglaciären, Rabots, Isfall, Riuko, Gallan, Unna Räita, Vaktpost, Ballinriehppe III, Stuorra, and Helags. All spatial data are projected in **SWEREF99 TM (EPSG:3006)**. The outlines shapefile uses ASCII area names (e.g. `Karsa`, `Unna_Raita`), which is also what the folders, files and `config.yaml` keys use.

## Data Sources

| Data  | Resolution | Description                                           |
|-------|---------|-------------------------------------------------------|
| Orthophotos | 0.4 m | 4-band (R, G, B, NIR) aerial imagery                  |
| Sentinel-2 | 10–20 m | Bands B3, B4, B8, B11, SCL were used for the earlier NDVI calibration |
| DSM   | 0.5 m | Photogrammetric surface model, one file per area named `{area}_DSM_<year>.tif` in `paths.dem_tiles_dir`; resampled to 1 m (`terrain_variables.dem_resample_target_m`) before the 1 m terrain variables are derived |
| TRI / SWI | 1 m & 20 m | Terrain Ruggedness Index / SAGA Wetness Index, computed with SAGA GIS by `Compute_TRI_SWI.py` from the clipped (TRI) and sink-filled (SWI) DEMs |
| Glacier outlines (08) | vector | Whole-glacier outlines (`paths.glacier_outlines_08`), used for glacier area and ice volume |
| Ice thickness | 100 m | Modelled ice thickness, Frank & van Pelt (2024) (`paths.ice_thickness_tif`, EPSG:25833) |
| 1960 glacier fronts | vector | Front lines for 13 of the study areas (`paths.fronts_gdb`, layer `Fronts_1960`, area name in the field `Glacier`; no line for Stuorra, Helags and Ballinriehppe III) |

## Configuration

All tunable settings — base paths, the study-area exclusion list, Random Forest
hyperparameters, cross-validation settings, sampling sizes, and thresholds
(vegetation fraction, geomorphon search radius, geodiversity window size,
etc.) live in **`config.yaml`** at the repository root, instead of being
hardcoded in each script.

To run the pipeline on your machine:

1. Open `config.yaml` and set `paths.base_dir` to your working directory and
   adjust any other paths that differ in your setup (including `paths.saga_cmd`
   and `paths.saga_env_bat` if your SAGA install is elsewhere).
2. Every script loads this file automatically via `config_utils.load_config()`.
   To use a config file at a different location (e.g. per-collaborator or
   per-study configs), set the `PROGLACIAL_CONFIG` environment variable to
   its path instead of editing `config.yaml` directly.

Settings you will change most often:

- `study_areas.only` — restrict every script to a list of areas (e.g. `["Suottas"]`) for a quick test run; leave `[]` for all areas.
- `features.use_tri` / `use_swi` — whether those layers are **sampled** and used. Re-run the sampling script and the RF script together after changing them (the sample shapefile's columns depend on them).
- `features.use_slope` / `use_hillshade` / `use_landforms` — whether these (always sampled) variables are used as **model features**; no re-sampling needed.
- `high_res_sampling` / `low_res` — sample sizes (cap per class), min distances, and the 20 m vegetation-fraction threshold.
- `study_areas.run_external_validation` — switch the external validation in `Veg_RF_polygon_cv.py` on or off.
- `display_names` — area names with Swedish characters for figures (`Study_area_stats.py` still has its own list at the top of the script).

A few scripts also have a short CONFIG block at the top for choices specific to that script (for example which area or resolution to run).

See the comments in `config.yaml` for what each setting controls and which
script(s) read it.

## Repository Structure

```
.
├── config.yaml                # Central configuration: paths, study areas, model/CV
│                               # settings, thresholds — edit this to adapt the pipeline
├── config_utils.py             # Loads config.yaml into an attribute-accessible object
├── raster_utils.py             # Grid-matching helper for the geodiversity scripts (rasterio.warp doesn't load in the ArcGIS Pro env)
├── arcgis_functions.py         # Shared ArcPy helpers (per-area shapefile selection, orthophoto clipping)
├── Proglacial_project.py       # Step 0: clip source orthophotos to each study area
├── Veg_RF_polygon_cv.py        # Step 1: RF vegetation classification with polygon-based cross-validation
├── count_training_pixels.py    # Read-only check: training pixels per class and polygon (same inputs as step 1)
├── High_res_script.py          # DSM/DEM helpers: mosaic, resample, clip, fill, terrain variable calculation, sampling
├── Variable_calculation.py     # Step 2: Terrain variables at 1 m from the DSM
├── Low_res_script.py           # Step 2: Terrain variables at 20 m from the native-resolution DSM
├── Compute_TRI_SWI.py          # Step 3: TRI and SWI via SAGA GIS (both resolutions)
├── Sample_areas_1m.py          # Step 4: Sample terrain variables + TRI/SWI + predicted vegetation at 1 m
├── Sample_areas_20m.py         # Step 4: Aggregate vegetation to 20 m; sample terrain variables + TRI/SWI
├── RF_block_test_auc.py        # Step 5: Main RF script (1 m or 20 m): block CV, AUC, permutation importance, PDP curves
├── RF_combined_figures.py      # Step 5: Combined rank heatmaps, importance figures and PDPs across all areas
├── RF_probability_maps.py      # Step 5: Probability, out-of-fold probability and residual rasters from the terrain RF
├── Front_zones_1960.py         # Vegetation and out-of-fold results on either side of the 1960 glacier front
├── Front_zones_summary.py      # One summary figure of the front zones for all areas
├── Selection_ratio.py          # Selection ratio and partial dependence plots
├── RF_block_test.py            # Earlier version of the 1 m RF script (superseded by RF_block_test_auc.py)
├── rf_vegetation_20m.py        # Earlier version of the 20 m RF script (superseded by RF_block_test_auc.py)
├── geodiversity_index_HL.py    # Step 6: Geodiversity index: sliding-window diversity (Landforms x TRI method)
├── geodiversity_index_PCA.py   # Step 6: Geodiversity index: PCA composite of terrain variables
├── geodiv_veg_all_areas.py     # Step 7: Geodiversity–vegetation correlation across all study areas
├── ndvi_validation.py          # Validate predicted vegetation rasters against S2 NDVI
├── Study_area_stats.py         # Study-area table: area, centroid, elevation, glacier area, ice thickness and volume
├── Hypsometry.py               # Hypsometric curves and Jiskoot hypsometric index of the proglacial areas
└── Terrain_3D.py               # 3D terrain figures of the study areas (static PNG and interactive HTML)
```

> **Note:** `Proglacial_project.py` used to also handle Sentinel-2
> reprojection/clipping and an OLS ortho-vs-S2 band correlation step (for
> calibrating ortho NDVI against Sentinel-2 NDVI, alongside the now-removed
> `Calibration_NDVI.py` / `NDVI_functions.py`). That preprocessing has been
> dropped — orthophoto clipping is the only output the current scripts
> depend on. It was run once earlier, and `ndvi_validation.py` still expects
> the `{area}_NDVI_S2.tif` rasters it produced (at
> `{paths.outputs_1m}/{area}/NDVI/`); regenerating them for a new area would
> require reimplementing that preprocessing.
>
> **TRI/SWI:** `Compute_TRI_SWI.py` derives them with SAGA GIS (QGIS's bundled
> `saga_cmd`; its parameters are under `saga:` in `config.yaml`) from the
> `{area}_DEM_clip.tif` (TRI) and `{area}_DEM_fill.tif` (SWI) written by
> `Variable_calculation.py` / `Low_res_script.py`, and writes them to
> `paths.tri_swi_1m_dir` / `paths.tri_swi_20m_dir` using the filename patterns in
> `geodiversity.*_filename_*`. They can also be produced by hand (e.g. in
> QGIS/SAGA) as long as they land there with the same filenames. They are
> needed by `Sample_areas_1m.py` / `Sample_areas_20m.py` (when `features.use_tri` /
> `use_swi` are on) and by the geodiversity index scripts, which read them
> directly. `Variable_calculation.py` and `Low_res_script.py` don't need them.
>
> **Predicted vegetation:** `Veg_RF_polygon_cv.py` is the only vegetation-
> classification script in the repo, so its output at
> `paths.predicted_vegetation_dir` (native 0.4 m orthophoto resolution — not
> resampled; NoData outside the study area) is the single canonical vegetation
> raster that every downstream step (`Sample_areas_1m.py`, `Sample_areas_20m.py`,
> `geodiv_veg_all_areas.py`, `ndvi_validation.py`) reads from. The terrain-variable
> scripts (`Variable_calculation.py`, `Low_res_script.py`) don't need it, so terrain
> variables can be computed before or independently of the vegetation classifier.

## Workflow

### Run order

**1 m** (with `study_areas.only: []` for all areas):

1. `Proglacial_project.py` — clip orthophotos
2. `Veg_RF_polygon_cv.py` — predicted vegetation rasters
3. `Variable_calculation.py` — terrain variables at 1 m (needs the DSM files only)
4. `Compute_TRI_SWI.py` — TRI/SWI (needs step 3)
5. `Sample_areas_1m.py` — sampling (needs steps 2, 3 and 4)
6. `RF_block_test_auc.py` with `RESOLUTION = 1`

**20 m** (needs the predicted vegetation from 1 m step 2 for the sampling; the 20 m terrain is derived from the DSM directly, not from the 1 m outputs):

1. `Low_res_script.py` — terrain variables at 20 m
2. `Compute_TRI_SWI.py` — TRI/SWI (needs step 1; it also (re)computes the 1 m rasters)
3. `Sample_areas_20m.py` — sampling
4. `RF_block_test_auc.py` with `RESOLUTION = 20`

Then `RF_combined_figures.py` (set `RESOLUTION` at the top) for the combined figures. Sample once the vegetation map is final: every re-sampling draws new random points and shifts the results slightly.

### 0. Orthophoto Preprocessing (`Proglacial_project.py`)
- Clips the source orthophoto (path from `paths.lookup_table_ortho`) to each study area polygon
- Produces `{area_name}_ortho_clip.tif` under `paths.outputs_1m/{area_name}/` — the input `Veg_RF_polygon_cv.py` reads
- Run this whenever source orthophotos change or a new study area is added

### 1. Vegetation Mapping (`Veg_RF_polygon_cv.py`)
- Train a Random Forest classifier per area (300 trees, max depth 20 by default — configurable) on 4-band orthophoto pixels sampled within training polygons (polygons outside the current study area boundary are dropped)
- Binary target: vegetation (1) vs. non-vegetation (2)
- Validation strategies:
  - Random 70/30 train–test split
  - Polygon-based StratifiedGroupKFold cross-validation (5 folds; both classes are spread across folds and per-class metrics only use folds containing that class)
  - "External" validation with additional polygons (Suottas, Vartas) — switchable via `study_areas.run_external_validation`
- Reports precision, recall, F1, accuracy and balanced accuracy, and exports a `classification_results_comparison.csv` with the delta between polygon CV and random split, per area and class
- Produces predicted vegetation rasters at 0.4 m resolution, NoData outside the study area
- `count_training_pixels.py` reports the training class balance (pixels and polygons per class) without training anything

### 2. Terrain Variables (`Variable_calculation.py`, `Low_res_script.py`, `High_res_script.py`)
- **1 m:** mosaic the DSM per study area, resample to the target analysis resolution (`terrain_variables.dem_resample_target_m`, 1 m by default; the native-resolution mosaic is kept as `{area}_DEM_native.tif`), then clip and fill sinks
- **20 m:** mosaic the native-resolution DSM over the study area **buffered by `low_res.dem_buffer_m`** (100 m by default; `{area}_DEM_native_buffered.tif`), resample it directly to 20 m (bypassing the 1 m grid), then clip and fill sinks. The terrain layers are derived on that buffered area and then clipped back to the exact polygon. Without the buffer, neighbourhood-based layers (slope, aspect, hillshade, landforms, TRI, SWI) come out as NoData along the study-area edge, which at 20 m removed a large share of the sample points in the small areas
- Derive terrain variables via ArcPy Spatial Analyst: slope, aspect (sin/cos), curvature, hillshade, landforms, distance from glacier
- Do *not* need the predicted vegetation raster or TRI/SWI

### 3. TRI and SWI (`Compute_TRI_SWI.py`)
- Runs SAGA GIS: Terrain Ruggedness Index from the clipped DEM, SAGA Wetness Index from the sink-filled DEM, for every area at both resolutions
- At 20 m the DEMs it reads are the buffered ones from `Low_res_script.py`, and the 20 m TRI/SWI are clipped back to the exact study area afterwards
- Skips areas whose DEMs don't exist yet and logs SAGA errors per area without stopping

### 4. Sampling (`Sample_areas_1m.py`, `Sample_areas_20m.py`)
- Create stratified random sample points (equal numbers per vegetation class) and extract all variable values, producing `{area_name}_samples.shp` — the input of the RF script
- **1 m:** the predicted vegetation raster is resampled to the target resolution; sample size is 10% of the smaller class, capped at 2000 per class (`high_res_sampling`)
- **20 m:** the 0.4 m vegetation is aggregated to 20 m (vegetation fraction) and a cell counts as vegetated at ≥ `low_res.veg_fraction_threshold`; sample size 50% of the smaller class, 50–500 per class (`low_res`)
- TRI and SWI are each skippable via `features.use_tri` / `use_swi`; temporary intermediates go to `paths.scratch_gdb`

### 5. RF with Block Cross-Validation (`RF_block_test_auc.py`, `RF_combined_figures.py`, `Selection_ratio.py`)
- `RF_block_test_auc.py` runs at 1 m or 20 m (`RESOLUTION` at the top): spatial block cross-validation to account for autocorrelation (200 m blocks at 1 m; 400 m at 20 m — configurable), plus a random 70/30 split for comparison
- Features: Distance, Elevation, Aspect (sin/cos) and Curvature, plus whichever of Slope, Hillshade, Landforms, TRI and SWI are switched on in `config.yaml`
- Metrics: accuracy, precision, recall, F1 and ROC AUC (block-CV mean ± SD per area), with `metrics_comparison.csv` giving the delta between block CV and random split — a large negative delta flags optimistic bias in the random split
- Permutation importance scored by accuracy, vegetation recall and ROC AUC, including AUC importance on held-out blocks and for grouped variables (Distance+Elevation, Slope+SWI), plus partial dependence plots and Spearman correlations per area
- Exports the importance tables and `pdp_curves.csv`; `RF_combined_figures.py` turns them into variable-ranking heatmaps (held-out AUC and vegetation recall) and one partial dependence figure for all areas
- Selection ratio analysis (`Selection_ratio.py`): compares observed vs. expected vegetation frequency across terrain variables (uses its own RF for the PDPs; its feature list is set inside the script)
- Areas with fewer than 10 spatial blocks (`MIN_BLOCKS_FOR_CONFIDENCE` in `RF_combined_figures.py`, read from `metrics_block_cv.csv`) are marked in the combined figures — an asterisk and footnote on the heatmaps, dashed lines in the PDP figure — because block CV and importances are very uncertain with so few blocks. This mostly concerns the smallest areas at 20 m (e.g. Helags, Ballinriehppe III, Vaktpost)
- `RF_combined_figures.py` also makes a rank-difference heatmap (vegetation-recall rank minus held-out AUC rank), combined importance bar figures (mean ± SD across areas) for AUC and recall, and per-area figures comparing 1 m and 20 m (saved under `paths.outputs_20m/Figures/`; they need results from both resolutions)
- `RF_block_test.py` and `rf_vegetation_20m.py` are the earlier versions of the RF script, kept for reference

#### Probability maps (`RF_probability_maps.py`)
- Set `AREA` (one area, or `None` for all selected areas) and `RESOLUTION` (1 or 20) at the top. Uses the same samples, features, spatial blocks and Random Forest settings as `RF_block_test_auc.py`
- Writes three rasters to `{area}/Probability_maps/` in the outputs folder of that resolution:
  - `_rf_probability.tif` — probability from one model fitted on all samples
  - `_rf_probability_oof.tif` — out-of-fold probability: each cell is predicted by the fold model that never saw its spatial block (cells in blocks without samples get the mean of all fold models)
  - `_rf_residual_oof.tif` — observed vegetation (1/0) minus the out-of-fold probability
- The samples are balanced, so the probabilities are **relative**, not the actual chance of vegetation. This also affects the size and sign of the residuals

### 6. Geodiversity Indices (`geodiversity_index_HL.py`, `geodiversity_index_PCA.py`)
- **Landforms x TRI index**: local diversity computed over a 10x10 pixel sliding window (configurable)
- **PCA index**: composite of Curvature, Landforms, TRI, and SWI; computed at both 1 m and 20 m
- Both indices classified into five levels (Very low to Very high)
- These read TRI/SWI directly, so they need the rasters from step 3 regardless of the `features.*` toggles
- The index rasters are written to `{area}/Geodiversity/Geodiversity_index/` (`geodiversity.index_subfolder`), not the Geodiversity folder itself, because the sampling scripts use every `.tif` directly in that folder as a predictor

### 7. Vegetation–Geodiversity Relationship (`geodiv_veg_all_areas.py`)
- Point-biserial correlation between predicted vegetation and geodiversity indices across all study areas. Vegetation is recoded to 1 (vegetated) and 0 (not) for this, so a positive r means higher index values on vegetated cells
- Calculation of dominant geodiversity class per study area at both 1 m and 20 m resolution

`ndvi_validation.py` independently validates predicted vegetation rasters against Sentinel-2 NDVI and can be run once the vegetation rasters and (pre-existing) NDVI_S2 rasters are available.

### 8. Zones split by the 1960 glacier front (`Front_zones_1960.py`)
- Splits each study area along its 1960 front line into surface **ice-free after 1960** (glacier side) and **ice-free before 1960** (outer side). Parts of a line outside the study area are ignored, and the line ends are extended slightly so they cross the boundary. The glacier side is the one closer on average to the glacier polygon (`paths.glacier_shp`) — check the zone map of each area
- Set `AREAS` at the top (currently `["Suottas"]`; `[]` = all selected areas that have a front line)
- Needs `{area}_predicted_vegetation_1m.tif`. The out-of-fold results are only produced for the resolutions where `RF_probability_maps.py` has been run for the area
- Per zone:
  - vegetation share in the 1 m predicted vegetation raster (also shown as a map of the predicted vegetation with the front line and both shares)
  - AUC of the out-of-fold probability within the zone (how well it separates vegetated from non-vegetated cells there; not comparable with the block-CV AUC)
  - vegetation share compared **at similar probability** (cells grouped by out-of-fold probability, `PROB_BINS`). This needs no adjustment of the probabilities
  - mean out-of-fold probability and residual. Because the probabilities are relative, don't interpret the mean residuals on their own
- A mismatch map of the whole study area (20 m by default, `MISMATCH_RESOLUTIONS`) highlights vegetated cells with a low out-of-fold probability and non-vegetated cells with a high one (`MISMATCH_LIMITS`, 0.2 and 0.8). It shows where the terrain model doesn't match the vegetation, not why
- A map of the younger zone shows vegetated cells and non-vegetated cells by probability (`POTENTIAL_LIMITS`). High-probability bare cells have terrain like vegetated ground: potential for vegetation, not a forecast
- Outputs:
  - `paths.outputs_1m/{area}/Front_zones/` — zone statistics (CSV) and zone polygons (shapefile)
  - `{outputs folder of the resolution}/{area}/Front_zones/` — out-of-fold statistics and probability-group CSVs, and the class raster of the younger zone (1 = vegetated; 2–4 = non-vegetated with low, middle and high probability)
  - `paths.outputs_1m/Figures/Front_zones/` — figures
- A run overwrites the files of the areas it processes; the combined vegetation bar chart only shows the areas in that run
- `Front_zones_summary.py` (run after `Front_zones_1960.py`; reads its CSVs) draws one figure for all areas: vegetation share per zone, AUC within each zone at 1 m and 20 m, and heatmaps of the older-minus-younger vegetation share at similar probability. Groups with fewer than 30 cells in either zone are not compared, and AUCs from zones with fewer than 30 vegetated cells are drawn as open markers

### 9. Study-area descriptions
- `Study_area_stats.py` writes `study_area_stats.csv` for the study-area table: area in km², centroid coordinates, elevation range and mean from the clipped DEM, and for the whole glacier its area (km²), mean and maximum ice thickness (m) and ice volume (10⁶ m³). The glacier is the 08 outline that overlaps the area's glacier polygon most. Volume is the sum of the 100 m thickness cells inside that outline times the cell area. Areas whose outline doesn't match the thickness raster (Helags, Ballinriehppe; `SKIP_ICE_AREAS` in the script) are `n/a`
- `Hypsometry.py` plots normalised hypsometric curves of the proglacial areas with the Jiskoot hypsometric index (1 m DEMs). Glaciers are not included, because the DSMs don't cover their full extent
- `Terrain_3D.py` draws each study area in 3D at true scale with north at the top: a PNG per area, an overview figure, and optionally an interactive HTML file with selectable vertical exaggeration (needs `plotly`; keep `plotly.min.js` in the same folder as the HTML files)

## Dependencies

### Python packages
- `arcpy` (ArcGIS Pro) — required for orthophoto clipping, terrain variable calculation and sampling (steps 0, 2, 4)
- `geopandas`, `fiona`, `shapely`
- `rasterio`
- `scikit-learn` (1.0 or later, for `StratifiedGroupKFold`)
- `numpy`, `pandas`, `scipy`
- `matplotlib`, `seaborn`
- `PyYAML` — for loading `config.yaml`
- `plotly` — optional, only for the interactive output of `Terrain_3D.py`

The vegetation classification, `Compute_TRI_SWI.py`, the RF scripts and the figure/table scripts don't need `arcpy`. `Front_zones_1960.py` needs Shapely 2.0 or later, and a GeoPandas installation that can read the front lines from the File Geodatabase.

### Software
- ArcGIS Pro with Spatial Analyst and Image Analyst extensions
- SAGA GIS (the copy bundled with QGIS works) for `Compute_TRI_SWI.py`

## Notes

- Base paths are centralised in `config.yaml` (`paths.base_dir`, plus per-input overrides) — edit that file to match your environment rather than the scripts.
- Study area outlines are read from `paths.outlines_shp`, and the per-area lookup tables (sun position for hillshade, orthophoto paths) from `paths.lookup_table_gd` / `paths.lookup_table_ortho` (all under `Data/Study_areas/` by default).
- Outputs are written to `paths.outputs_1m` (1 m, `Data/Outputs_1m/` by default) and `paths.outputs_20m` (20 m, `Data/Outputs_20m/`).
