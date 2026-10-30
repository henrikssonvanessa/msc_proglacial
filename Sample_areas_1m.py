"""
Step 4 (1 m) — Sample terrain variables + TRI/SWI + predicted vegetation at 1 m.

Split out from Variable_calculation.py so terrain variables can be computed
(and inspected) independently of the predicted vegetation raster — this is
the only script in the 1 m pipeline that needs Veg_RF_polygon_cv.py's output.
Run this after Variable_calculation.py (terrain variables),
Veg_RF_polygon_cv.py (predicted vegetation) and, if TRI/SWI are enabled,
Compute_TRI_SWI.py have been run for the areas you want sampled.

For each study area, calls High_res_script.py's sample_areas():
  - Resamples the predicted vegetation raster to the target analysis
    resolution (terrain_variables.dem_resample_target_m) and adds it, along
    with TRI/SWI (each skippable via config), to the terrain variable rasters
    Variable_calculation.py already produced
  - Creates stratified random sample points (equal numbers per vegetation class:
    high_res_sampling.sample_fraction of the smaller class, capped at
    sample_max_per_class, at least min_sample_distance_m apart) and extracts all
    variable values, producing {area_name}_samples.shp — the input
    RF_block_test_auc.py reads (with RESOLUTION = 1)

Sampled variables:
  - Always: the terrain variables from Variable_calculation.py (slope, aspect
    sin/cos, hillshade, landforms, distance, curvature, elevation) and the
    resampled vegetation raster. Whether Slope, Hillshade and Landforms are used
    as model features is decided later by features.use_slope / use_hillshade /
    use_landforms, so changing those does not require re-sampling.
  - Optional, via features.use_tri / use_swi: TRI and SWI, the rasters computed
    by Compute_TRI_SWI.py (SAGA GIS) in paths.tri_swi_1m_dir. The sample
    shapefile's columns depend on which of these were sampled, so
    RF_block_test_auc.py must be run with the same toggles — re-run this script
    whenever you change use_tri / use_swi.

All paths, the TRI/SWI toggles and the sampling settings are read from
config.yaml. Temporary intermediates go to paths.scratch_gdb.

Requires: arcpy (ArcGIS Pro with Spatial Analyst and Image Analyst extensions), PyYAML
"""

import os

import arcpy
import geopandas as gpd
from pathlib import Path
from High_res_script import sample_areas

from config_utils import load_config, resolve_path

cfg = load_config()
os.chdir(cfg.paths.base_dir)
print(os.getcwd())

# Allow overwriting existing output files
arcpy.env.overwriteOutput = True

# Use the project geodatabase for temporary intermediates (e.g. from
# CreateSpatialSamplingLocations) instead of arcpy's default %TEMP%\scratch.gdb
arcpy.env.scratchWorkspace = resolve_path(cfg, cfg.paths.scratch_gdb)

shp_path = cfg.paths.outlines_shp
arcgis_toolbox_path = cfg.paths.arcgis_toolbox_data_management
predicted_vegetation_dir = resolve_path(cfg, cfg.paths.predicted_vegetation_dir)
tri_swi_1m_dir = resolve_path(cfg, cfg.paths.tri_swi_1m_dir)
outputs_1m_dir = cfg.paths.outputs_1m
dem_resample_target_m = cfg.terrain_variables.dem_resample_target_m

# Load study area polygons
study_areas = gpd.read_file(shp_path)
study_areas = study_areas.drop(index=cfg.study_areas.exclude_indices)
if cfg.study_areas.only:
    study_areas = study_areas[study_areas["Glacier_na"].isin(cfg.study_areas.only)]

# ── Main loop: sample each study area ──────────────────────────────────────────
for area in study_areas.itertuples():
    area_name = area.Glacier_na

    geodiv_out_dir = Path(f"{outputs_1m_dir}/{area_name}/Geodiversity")
    # The 1 m DEM produced by Variable_calculation.py's mosaic_dem() — must
    # already exist; run Variable_calculation.py first if it doesn't.
    merged_dem_path = str(geodiv_out_dir / f"{area_name}_DEM.tif")

    print(f"Processing: {area_name}")

    # TRI/SWI are pre-computed elsewhere (e.g. QGIS/SAGA) — not derived by this script
    tri_file_path = f"{tri_swi_1m_dir}/{cfg.geodiversity.tri_filename_1m.format(area=area_name)}"
    swi_file_path = f"{tri_swi_1m_dir}/{cfg.geodiversity.swi_filename_1m.format(area=area_name)}"
    sample_areas(str(geodiv_out_dir), area_name, merged_dem_path, arcgis_toolbox_path,
                predicted_vegetation_dir, tri_file_path, swi_file_path,
                cfg.high_res_sampling.sample_fraction, cfg.high_res_sampling.sample_max_per_class,
                cfg.high_res_sampling.min_sample_distance_m,
                use_tri=cfg.features.use_tri, use_swi=cfg.features.use_swi,
                target_resolution_m=dem_resample_target_m)
    print("Study area sampled.")
