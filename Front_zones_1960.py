#!/usr/bin/env python
# coding: utf-8
"""
Vegetation and out-of-fold residuals on either side of the 1960 glacier front.

The 1960 front line (paths.fronts_gdb, field "Glacier") splits each study area in two:
  Ice-free after 1960    the glacier side of the line (younger surface)
  Ice-free before 1960   the outer side of the line (older surface)
Only the study area counts: a part of the line outside it is ignored, so the two zones
together are the whole study area. Small pieces cut off by the line get the zone of the
side they are on. The glacier side is the side with the smaller mean distance to the
glacier polygon (paths.glacier_shp) - check this in the zone map of each area.

For each zone:
  - share of vegetation in the predicted vegetation raster at 1 m
    ({area}_predicted_vegetation_1m.tif, 1 = vegetation, 2 = non-vegetation)
  - out-of-fold (OOF) results at each resolution for which RF_probability_maps.py has been
    run: observed vegetation share, AUC within the zone, mean OOF probability and mean
    residual (observed - OOF probability) over the cells that have a residual. Cells are
    assigned by their centre.

AUC within the zone: how well the OOF probability ranks vegetated above bare cells inside
that zone (0.5 = no better than chance, 1 = perfect), to compare how well the terrain model
separates them in the two zones. It uses all cells of the zone, so it is not comparable with
the block-CV AUC of RF_block_test_auc.py (balanced sample points, mean over folds, whole
area). It also depends on how much the terrain varies within a zone.

Reading the residuals: the Random Forest is trained on balanced samples, so its
probabilities are not calibrated to how common vegetation is in the area. Where vegetation
covers less than half of an area, the residuals tend to be negative overall, so the sign of a
zone's mean residual says little by itself. The offset is also not the same at all
probability levels (it is largest for mid-range probabilities), so the difference between
the two zones is affected too when their mean probabilities differ. Treat the residual
comparison with caution unless the probabilities are first adjusted for how common
vegetation is. The model also includes distance from the glacier and elevation, so part of
an age effect is already in the probabilities, and the zones differ in terrain, so a
difference is not due to age alone.

Comparison at similar probability (needs no adjustment of the probabilities): the cells are
grouped by OOF probability (PROB_BINS), and the observed vegetation share is compared between
the two zones within each group - where the terrain model rates the ground about equally, is
vegetation more common on the older side? Check that the mean probability of the two zones
within a group is similar. Neighbouring cells are not independent, so the cell counts should
not be read as the number of independent observations.

Data outputs, one folder per study area and resolution.
{paths.outputs_1m}/{area}/Front_zones/:
  {area}_front_zones_stats.csv             one row per zone: size and 1 m vegetation
  {area}_front_zones_1960.shp              the zone polygons (e.g. to view in ArcGIS)
{paths.outputs_1m or outputs_20m}/{area}/Front_zones/, for each resolution {res} with OOF
results (so 20 m results are under outputs_20m):
  {area}_front_zones_oof_stats_{res}m.csv         one row per zone: AUC, probability, residual
  {area}_front_zones_probability_bins_{res}m.csv  one row per probability group and zone
  {area}_young_zone_potential_{res}m.tif          class raster of the younger zone: 1 vegetated,
                                                  2-4 non-vegetated with low/middle/high OOF
                                                  probability (POTENTIAL_LIMITS)
  {area}_terrain_mismatch_{res}m.tif              (MISMATCH_RESOLUTIONS) whole study area:
                                                  1 no clear mismatch, 2 vegetated with low
                                                  probability, 3 non-vegetated with high
                                                  probability (MISMATCH_LIMITS)

Figures, {paths.outputs_1m}/Figures/Front_zones/:
  {area}_front_zones.png                          zone map with the front line and glacier polygon
  {area}_front_zones_vegetation_map.png           1 m predicted vegetation with the front line
                                                  and each zone's vegetation share
  {area}_front_zones_probability_bins_{res}m.png  the comparison at similar probability
  {area}_young_zone_potential_{res}m.png          map of the younger zone. High-probability bare
                                                  cells have terrain like vegetated ground:
                                                  potential for vegetation, not a forecast.
  {area}_terrain_mismatch_{res}m.png              where the OOF probability clearly disagrees
                                                  with the vegetation. A mismatch does not say
                                                  why; with balanced samples, non-vegetated
                                                  cells with high probability are expected to
                                                  be more common than the opposite case.
  front_zones_vegetation.png                      vegetation share per zone, areas of the run

A run overwrites the files of the areas it processes (and front_zones_vegetation.png).

Requires: rasterio, geopandas, shapely, scikit-learn, numpy, pandas, matplotlib, PyYAML
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask as rio_mask
from rasterio.features import geometry_mask
import shapely
from sklearn.metrics import roc_auc_score
from shapely.geometry import LineString, mapping
from shapely.ops import linemerge, split, unary_union
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from config_utils import load_config

cfg = load_config()
os.chdir(cfg.paths.base_dir)
print(os.getcwd())

# ── CONFIG ────────────────────────────────────────────────────────────────────
AREAS         = []   # Glacier_na names to process; [] = every selected area that has a front line
FRONT_LAYER   = "Fronts_1960"
FRONT_YEAR    = 1960
SNAP_EXTEND_M = 1.0      # line ends are extended this far so they cross the study-area boundary
POINT_SPACING = 10.0     # metres, point grid used to find which side is closer to the glacier
RESOLUTIONS   = (1, 20)  # resolutions to look for RF_probability_maps.py outputs at
PROB_BINS     = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]   # OOF probability groups compared between the zones
MIN_CELLS_PER_BIN = 30   # groups with fewer cells in a zone are hatched in the figure
POTENTIAL_LIMITS  = (0.4, 0.6)   # OOF probability limits for non-vegetated cells in the younger-zone map
# Clear mismatches between observed vegetation and the OOF probability: vegetated cells below the
# first limit (residual > 1 - limit) and non-vegetated cells at or above the second (residual <= -limit)
MISMATCH_LIMITS      = (0.2, 0.8)
MISMATCH_RESOLUTIONS = (20,)     # resolutions to draw the mismatch map at (single cells get speckled at 1 m)
AFTER  = f"Ice-free after {FRONT_YEAR}"
BEFORE = f"Ice-free before {FRONT_YEAR}"
ZONE_COLORS   = {AFTER: '#6a9bc9', BEFORE: '#ffa940'}
DISPLAY_NAMES = vars(cfg.display_names)   # area names with Swedish characters, for figures
# ─────────────────────────────────────────────────────────────────────────────

study_areas = gpd.read_file(cfg.paths.outlines_shp)
study_areas = study_areas.drop(index=cfg.study_areas.exclude_indices)
if cfg.study_areas.only:
    study_areas = study_areas[study_areas["Glacier_na"].isin(cfg.study_areas.only)]

fronts = gpd.read_file(cfg.paths.fronts_gdb, layer=FRONT_LAYER).to_crs(study_areas.crs)
glaciers = gpd.read_file(cfg.paths.glacier_shp).to_crs(study_areas.crs)
glaciers["geometry"] = glaciers.geometry.make_valid()

selected = [a for a in study_areas["Glacier_na"] if not AREAS or a in AREAS]
missing = [a for a in selected if a not in set(fronts["Glacier"])]
if missing:
    print(f"No {FRONT_YEAR} front line (skipped): {', '.join(missing)}")
selected = [a for a in selected if a not in missing]

fig_folder = Path(cfg.paths.outputs_1m) / "Figures" / "Front_zones"
fig_folder.mkdir(parents=True, exist_ok=True)


def outputs_root(resolution):
    return Path(cfg.paths.outputs_1m if resolution == 1 else cfg.paths.outputs_20m)


def area_folder(name, resolution=1):
    """Folder for an area's data outputs (outside Geodiversity, whose .tif files are all treated as predictors)."""
    folder = outputs_root(resolution) / name / "Front_zones"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def area_label(name):
    return DISPLAY_NAMES.get(name, name.replace("_", " "))


def extend_line(line, distance):
    """The line with both ends pushed `distance` metres further in their own direction."""
    coords = np.array([c[:2] for c in line.coords])

    def push(end, previous):
        direction = end - previous
        return end + direction / np.linalg.norm(direction) * distance

    return LineString([push(coords[0], coords[1]), *coords, push(coords[-1], coords[-2])])


def cut_by_front(polygon, front_features):
    """
    Pieces of the study area after cutting it along the front line(s), taken as digitised.
    Don't union the geometries first: that breaks a line that crosses itself into parts at the
    crossing, and parts that no longer reach across the area don't cut it.
    """
    pieces = [polygon]
    for front in front_features:
        merged = linemerge(front) if front.geom_type == 'MultiLineString' else front
        if not merged.is_simple:
            print("  ⚠ The front line crosses or touches itself — check the zone map")
        for line in getattr(merged, 'geoms', [merged]):
            line = extend_line(line, SNAP_EXTEND_M)
            pieces = [p for piece in pieces for p in split(piece, line).geoms]
    return [p for p in pieces if p.geom_type == 'Polygon' and p.area > 0]


def sides_of_line(pieces):
    """
    0 or 1 for every piece: pieces that share a border lie on opposite sides of the line
    (the line is the only thing that separates them). -1 if a piece touches no other piece.
    """
    n = len(pieces)
    borders = [p.boundary for p in pieces]
    neighbours = [[j for j in range(n) if j != i
                   and borders[i].intersection(borders[j].buffer(0.01)).length > 0.5] for i in range(n)]
    side = [-1] * n
    start = max(range(n), key=lambda i: pieces[i].area)
    side[start] = 0
    queue = [start]
    while queue:
        i = queue.pop()
        for j in neighbours[i]:
            if side[j] == -1:
                side[j] = 1 - side[i]
                queue.append(j)
            elif side[j] == side[i]:
                print("  ⚠ The two sides of the line could not be told apart consistently — check the zone map")
    return side


def mean_distance(geometry, target):
    """Mean distance (m) from a grid of points inside `geometry` to `target`."""
    x0, y0, x1, y1 = geometry.bounds
    xx, yy = np.meshgrid(np.arange(x0, x1, POINT_SPACING), np.arange(y0, y1, POINT_SPACING))
    inside = shapely.contains_xy(geometry, xx.ravel(), yy.ravel())
    return shapely.distance(shapely.points(xx.ravel()[inside], yy.ravel()[inside]), target).mean()


def make_zones(area_name, polygon):
    """{AFTER: geometry, BEFORE: geometry} for one study area, or None if it can't be split."""
    pieces = cut_by_front(polygon, fronts[fronts["Glacier"] == area_name].geometry.values)
    if len(pieces) < 2:
        print(f"  ⚠ {area_name}: the front line does not split the study area — skipping")
        return None
    side = sides_of_line(pieces)
    unassigned = sum(p.area for p, s in zip(pieces, side) if s == -1)
    if unassigned:
        print(f"  ⚠ {area_name}: {unassigned:.0f} m² could not be assigned to a side and is left out")
    groups = [unary_union([p for p, s in zip(pieces, side) if s == k]) for k in (0, 1)]
    glacier = unary_union(glaciers[glaciers["Glacier_na"] == area_name].geometry.values)
    if glacier.is_empty:
        print(f"  ⚠ {area_name}: no glacier polygon, cannot tell which side is younger — skipping")
        return None
    young = int(np.argmin([mean_distance(g, glacier) for g in groups]))
    return {AFTER: groups[young], BEFORE: groups[1 - young]}


def zone_values(path, geometry):
    """Valid values of band 1 inside the zone (cell centres), and the cell area in m²."""
    with rasterio.open(path) as src:
        data = rio_mask(src, [mapping(geometry)], crop=True, filled=False)[0][0]
        cell_area = abs(src.res[0] * src.res[1])
    return data, cell_area


def vegetation_stats(area_name, geometry):
    """Vegetation share of the 1 m predicted vegetation raster inside the zone."""
    path = Path(cfg.paths.outputs_1m) / area_name / "Geodiversity" / f"{area_name}_predicted_vegetation_1m.tif"
    if not path.exists():
        print(f"  ⚠ {area_name}: {path.name} not found")
        return {}
    data, cell_area = zone_values(path, geometry)
    values = data.compressed()
    n_veg, n_other = int((values == 1).sum()), int((values == 2).sum())
    if n_veg + n_other == 0:
        return {}
    return {"Vegetation 1 m (%)": round(100 * n_veg / (n_veg + n_other), 1),
            "Vegetated area (ha)": round(n_veg * cell_area / 10_000, 2),
            "Raster coverage (%)": round(100 * (n_veg + n_other) * cell_area / geometry.area, 1)}


def oof_cells(area_name, geometry, resolution):
    """
    (observed vegetation 1/0, OOF probability) of the cells inside the zone that have a residual,
    or None if RF_probability_maps.py has not been run for the area at this resolution.
    """
    outputs = cfg.paths.outputs_1m if resolution == 1 else cfg.paths.outputs_20m
    folder = Path(outputs) / area_name / "Probability_maps"
    residual_path = folder / f"{area_name}_rf_residual_oof.tif"
    oof_path = folder / f"{area_name}_rf_probability_oof.tif"
    if not (residual_path.exists() and oof_path.exists()):
        return None
    residual, _ = zone_values(residual_path, geometry)
    oof, _ = zone_values(oof_path, geometry)
    valid = ~(np.ma.getmaskarray(residual) | np.ma.getmaskarray(oof))
    if not valid.any():
        return None
    prob = oof.data[valid].astype(float)
    observed = np.rint(residual.data[valid].astype(float) + prob)    # residual = observed - probability
    return observed, prob


def residual_stats(cells, resolution):
    """Observed vegetation, OOF AUC, mean OOF probability and mean residual of a zone's cells."""
    observed, prob = cells
    tag = f"{resolution} m"
    # AUC within the zone: how well the OOF probability ranks vegetated above bare cells (needs both)
    auc = round(float(roc_auc_score(observed, prob)), 3) if len(np.unique(observed)) == 2 else np.nan
    return {f"Cells with residual {tag}": len(prob),
            f"OOF AUC within zone {tag}": auc,
            f"Observed veg {tag} (%)": round(100 * float(observed.mean()), 1),
            f"Mean OOF probability {tag}": round(float(prob.mean()), 3),
            f"Mean OOF residual {tag}": round(float((observed - prob).mean()), 3)}


def bin_rows(area_name, zone, cells, resolution):
    """Observed vegetation share of a zone's cells within each OOF probability group."""
    observed, prob = cells
    group = np.clip(np.digitize(prob, PROB_BINS) - 1, 0, len(PROB_BINS) - 2)    # 1.0 goes in the last group
    out = []
    for k, (low, high) in enumerate(zip(PROB_BINS[:-1], PROB_BINS[1:])):
        sel = group == k
        out.append({"Area": area_label(area_name), "Resolution (m)": resolution,
                    "OOF probability": f"{low:.1f}–{high:.1f}", "Zone": zone, "Cells": int(sel.sum()),
                    "Vegetated (%)": round(100 * float(observed[sel].mean()), 1) if sel.any() else np.nan,
                    "Mean OOF probability": round(float(prob[sel].mean()), 3) if sel.any() else np.nan})
    return out


def plot_probability_bins(area_name, table, resolution):
    """Vegetated share per OOF probability group, before vs after the front year."""
    labels = list(dict.fromkeys(table["OOF probability"]))
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for offset, zone in ((-0.2, AFTER), (0.2, BEFORE)):
        part = table[table["Zone"] == zone].set_index("OOF probability").loc[labels]
        bars = ax.bar(x + offset, part["Vegetated (%)"].fillna(0), width=0.4, color=ZONE_COLORS[zone], label=zone)
        for bar, share, n in zip(bars, part["Vegetated (%)"], part["Cells"]):
            if n < MIN_CELLS_PER_BIN:
                bar.set_hatch('///')
                bar.set_alpha(0.5)
            text = f"n={n}" if np.isnan(share) else f"{share:.0f} %\nn={n}"
            ax.annotate(text, (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_xlabel("Out-of-fold probability of vegetation (terrain model)")
    ax.set_ylabel("Observed vegetation (% of cells)")
    ax.set_title(f"{area_label(area_name)}, {resolution} m — vegetation where the model rates the terrain alike")
    ax.set_ylim(0, 112)
    handles, _ = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor='white', edgecolor='grey', hatch='///',
                         label=f'fewer than {MIN_CELLS_PER_BIN} cells'))
    ax.legend(handles=handles, loc='upper left')
    fig.savefig(fig_folder / f"{area_name}_front_zones_probability_bins_{resolution}m.png",
                bbox_inches='tight', dpi=150)
    plt.close(fig)


def plot_zone_map(area_name, polygon, zones):
    front = fronts[fronts["Glacier"] == area_name]
    glacier = glaciers[glaciers["Glacier_na"] == area_name]
    fig, ax = plt.subplots(figsize=(8, 8))
    for zone, geometry in zones.items():
        gpd.GeoSeries([geometry]).plot(ax=ax, color=ZONE_COLORS[zone], edgecolor='none')
    gpd.GeoSeries([polygon]).boundary.plot(ax=ax, color='black', linewidth=0.8)
    glacier.plot(ax=ax, color='lightgrey', edgecolor='grey', alpha=0.8)
    front.plot(ax=ax, color='black', linewidth=2, linestyle='--')
    handles = [Patch(color=ZONE_COLORS[z], label=z) for z in (AFTER, BEFORE)]
    handles += [Line2D([0], [0], color='black', linewidth=2, linestyle='--', label=f'Front {FRONT_YEAR}'),
                Patch(facecolor='lightgrey', edgecolor='grey', label='Glacier polygon')]
    ax.legend(handles=handles, loc='best', fontsize=10)
    ax.set_title(f"{area_label(area_name)} — zones split by the {FRONT_YEAR} front", fontsize=13)
    ax.set_aspect('equal')
    ax.set_axis_off()
    fig.savefig(fig_folder / f"{area_name}_front_zones.png", bbox_inches='tight', dpi=150)
    plt.close(fig)


def raster_extent(transform, shape):
    """imshow extent (left, right, bottom, top) of a north-up raster."""
    return (transform.c, transform.c + transform.a * shape[1], transform.f + transform.e * shape[0], transform.f)


def plot_vegetation_map(area_name, polygon, zones, shares):
    """
    1 m predicted vegetation with the front line on top; the title gives the vegetation share of
    each zone. `shares` is {zone: vegetation %}.
    """
    path = Path(cfg.paths.outputs_1m) / area_name / "Geodiversity" / f"{area_name}_predicted_vegetation_1m.tif"
    if not path.exists() or not shares:
        return
    with rasterio.open(path) as src:
        data = src.read(1, masked=True).filled(0)
        extent = raster_extent(src.transform, data.shape)
    veg = np.ma.masked_where(~np.isin(data, (1, 2)), data)           # 1 = vegetation, 2 = non-vegetation
    colors = {1: ('#31a354', "Predicted vegetation"), 2: ('#e8e1d1', "Non-vegetated")}

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(veg, cmap=ListedColormap([colors[1][0], colors[2][0]]), vmin=0.5, vmax=2.5, extent=extent,
              interpolation='antialiased', interpolation_stage='rgba', zorder=0)   # blend colours, not class codes
    gpd.GeoSeries([polygon]).boundary.plot(ax=ax, color='black', linewidth=0.8, zorder=1)
    glacier = glaciers[glaciers["Glacier_na"] == area_name]
    glacier.plot(ax=ax, color='#c6e2f5', edgecolor='grey', zorder=1)
    fronts[fronts["Glacier"] == area_name].plot(ax=ax, color='black', linewidth=1.8, linestyle='--', zorder=2)

    handles = [Patch(facecolor=color, edgecolor='grey', label=label) for color, label in colors.values()]
    handles += [Line2D([0], [0], color='black', linewidth=1.8, linestyle='--', label=f'Front {FRONT_YEAR}'),
                Patch(facecolor='#c6e2f5', edgecolor='grey', label='Glacier polygon')]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=10)

    x0, y0, x1, y1 = unary_union([polygon, *glacier.geometry]).bounds
    ax.set_xlim(x0 - 50, x1 + 50)
    ax.set_ylim(y0 - 50, y1 + 50)
    ax.set_aspect('equal')
    ax.set_axis_off()
    # the shares go in the title: labels on the map would cover the line in narrow zones
    summary = "     ".join(f"{zone}: {shares[zone]:.1f} %" for zone in (AFTER, BEFORE) if zone in shares)
    ax.set_title(f"{area_label(area_name)} — predicted vegetation (1 m) and the {FRONT_YEAR} glacier front\n"
                 f"{summary}", fontsize=12)
    fig.savefig(fig_folder / f"{area_name}_front_zones_vegetation_map.png", bbox_inches='tight', dpi=200)
    plt.close(fig)


def map_potential(area_name, polygon, zones, resolution):
    """
    Map and class raster of the younger zone: vegetated cells, and non-vegetated cells grouped
    by OOF probability. Needs the RF_probability_maps.py outputs at this resolution.
    Raster codes: 1 vegetated, 2-4 non-vegetated with low, middle and high probability.
    """
    outputs = cfg.paths.outputs_1m if resolution == 1 else cfg.paths.outputs_20m
    folder = Path(outputs) / area_name / "Probability_maps"
    with rasterio.open(folder / f"{area_name}_rf_probability_oof.tif") as src:
        prob = src.read(1, masked=True)
        profile, transform = src.profile, src.transform
        cell_area = abs(src.res[0] * src.res[1])
    with rasterio.open(folder / f"{area_name}_rf_residual_oof.tif") as src:
        residual = src.read(1, masked=True)
    inside = ~geometry_mask([mapping(zones[AFTER])], out_shape=prob.shape, transform=transform)
    valid = inside & ~np.ma.getmaskarray(prob) & ~np.ma.getmaskarray(residual)
    vegetated = np.rint(residual.filled(0) + prob.filled(0)) == 1    # residual = observed - probability
    p = prob.filled(0)

    low, high = POTENTIAL_LIMITS
    classes = np.zeros(prob.shape, dtype=np.uint8)                   # 0 = outside the younger zone
    classes[valid & vegetated] = 1
    classes[valid & ~vegetated & (p < low)] = 2
    classes[valid & ~vegetated & (p >= low) & (p < high)] = 3
    classes[valid & ~vegetated & (p >= high)] = 4

    profile.update(dtype="uint8", nodata=0, count=1)
    tif_path = area_folder(area_name, resolution) / f"{area_name}_young_zone_potential_{resolution}m.tif"
    with rasterio.open(tif_path, "w", **profile) as dst:
        dst.write(classes, 1)

    styles = {1: ('#31a354', "Vegetated"),
              2: ('#f0f0f0', f"Non-vegetated, probability < {low}"),
              3: ('#bcbddc', f"Non-vegetated, probability {low}–{high}"),
              4: ('#54278f', f"Non-vegetated, probability ≥ {high}")}

    def extent(t, shape):
        return (t.c, t.c + t.a * shape[1], t.f + t.e * shape[0], t.f)

    fig, ax = plt.subplots(figsize=(9, 9))
    hillshade_path = Path(cfg.paths.outputs_1m) / area_name / "Geodiversity" / f"{area_name}_hillshade.tif"
    if hillshade_path.exists():                                      # grey relief as background
        with rasterio.open(hillshade_path) as src:
            hillshade = src.read(1, masked=True)
            ax.imshow(hillshade, cmap='gray', extent=extent(src.transform, hillshade.shape), alpha=0.55, zorder=0)
    ax.imshow(np.ma.masked_equal(classes, 0), cmap=ListedColormap([styles[k][0] for k in range(1, 5)]),
              vmin=0.5, vmax=4.5, extent=extent(transform, classes.shape), interpolation='nearest',
              alpha=0.85, zorder=1)
    gpd.GeoSeries([polygon]).boundary.plot(ax=ax, color='black', linewidth=0.8, zorder=2)
    glaciers[glaciers["Glacier_na"] == area_name].plot(ax=ax, color='#c6e2f5', edgecolor='grey', zorder=2)
    fronts[fronts["Glacier"] == area_name].plot(ax=ax, color='black', linewidth=2, linestyle='--', zorder=3)

    handles = [Patch(facecolor=color, edgecolor='grey',
                     label=f"{label} ({(classes == k).sum() * cell_area / 10_000:.1f} ha)")
               for k, (color, label) in styles.items()]
    handles += [Line2D([0], [0], color='black', linewidth=2, linestyle='--', label=f'Front {FRONT_YEAR}'),
                Patch(facecolor='#c6e2f5', edgecolor='grey', label='Glacier polygon')]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=10)

    x0, y0, x1, y1 = unary_union([polygon, *glaciers[glaciers["Glacier_na"] == area_name].geometry]).bounds
    ax.set_xlim(x0 - 50, x1 + 50)
    ax.set_ylim(y0 - 50, y1 + 50)
    ax.set_aspect('equal')
    ax.set_axis_off()
    ax.set_title(f"{area_label(area_name)} — surface ice-free after {FRONT_YEAR} ({resolution} m)\n"
                 "Non-vegetated cells by out-of-fold probability of the terrain model", fontsize=13)
    fig.savefig(fig_folder / f"{area_name}_young_zone_potential_{resolution}m.png", bbox_inches='tight', dpi=150)
    plt.close(fig)


def map_mismatch(area_name, polygon, zones, resolution):
    """
    Map and class raster of the whole study area highlighting the cells where the terrain model's
    OOF probability clearly disagrees with the observed vegetation. Prints the share per zone.
    Raster codes: 1 no clear mismatch, 2 vegetated with low probability, 3 non-vegetated with
    high probability.
    """
    folder = outputs_root(resolution) / area_name / "Probability_maps"
    with rasterio.open(folder / f"{area_name}_rf_probability_oof.tif") as src:
        prob = src.read(1, masked=True)
        profile, transform = src.profile, src.transform
        cell_area = abs(src.res[0] * src.res[1])
    with rasterio.open(folder / f"{area_name}_rf_residual_oof.tif") as src:
        residual = src.read(1, masked=True)
    inside = ~geometry_mask([mapping(polygon)], out_shape=prob.shape, transform=transform)
    valid = inside & ~np.ma.getmaskarray(prob) & ~np.ma.getmaskarray(residual)
    vegetated = np.rint(residual.filled(0) + prob.filled(0)) == 1    # residual = observed - probability
    p = prob.filled(0)

    low, high = MISMATCH_LIMITS
    classes = np.zeros(prob.shape, dtype=np.uint8)                   # 0 = outside the study area
    classes[valid] = 1
    classes[valid & vegetated & (p < low)] = 2
    classes[valid & ~vegetated & (p >= high)] = 3

    profile.update(dtype="uint8", nodata=0, count=1)
    tif_path = area_folder(area_name, resolution) / f"{area_name}_terrain_mismatch_{resolution}m.tif"
    with rasterio.open(tif_path, "w", **profile) as dst:
        dst.write(classes, 1)

    styles = {1: ('#e3e3e3', "No clear mismatch"),
              2: ('#1a7f37', f"Vegetated, probability < {low}"),
              3: ('#c2185b', f"Non-vegetated, probability ≥ {high}")}

    for zone, geometry in zones.items():
        in_zone = valid & ~geometry_mask([mapping(geometry)], out_shape=prob.shape, transform=transform)
        n = max(1, int(in_zone.sum()))
        print(f"  Mismatch {resolution} m, {zone}: "
              f"vegetated with low probability {(classes[in_zone] == 2).sum()} cells ({(classes[in_zone] == 2).sum() / n:.1%}), "
              f"non-vegetated with high probability {(classes[in_zone] == 3).sum()} cells "
              f"({(classes[in_zone] == 3).sum() / n:.1%}), of {int(in_zone.sum())} cells")

    fig, ax = plt.subplots(figsize=(9, 9))
    hillshade_path = Path(cfg.paths.outputs_1m) / area_name / "Geodiversity" / f"{area_name}_hillshade.tif"
    if hillshade_path.exists():                                      # grey relief as background
        with rasterio.open(hillshade_path) as src:
            hillshade = src.read(1, masked=True)
            ax.imshow(hillshade, cmap='gray', extent=raster_extent(src.transform, hillshade.shape),
                      alpha=0.55, zorder=0)
    extent = raster_extent(transform, classes.shape)
    ax.imshow(np.ma.masked_not_equal(classes, 1), cmap=ListedColormap([styles[1][0]]), extent=extent,
              interpolation='nearest', alpha=0.55, zorder=1)         # lets the relief show through
    ax.imshow(np.ma.masked_less(classes, 2), cmap=ListedColormap([styles[2][0], styles[3][0]]),
              vmin=1.5, vmax=3.5, extent=extent, interpolation='nearest', zorder=2)
    gpd.GeoSeries([polygon]).boundary.plot(ax=ax, color='black', linewidth=0.8, zorder=3)
    glacier = glaciers[glaciers["Glacier_na"] == area_name]
    glacier.plot(ax=ax, color='#c6e2f5', edgecolor='grey', zorder=3)
    fronts[fronts["Glacier"] == area_name].plot(ax=ax, color='black', linewidth=2, linestyle='--', zorder=4)

    handles = [Patch(facecolor=color, edgecolor='grey',
                     label=f"{label} ({(classes == k).sum() * cell_area / 10_000:.1f} ha)")
               for k, (color, label) in styles.items()]
    handles += [Line2D([0], [0], color='black', linewidth=2, linestyle='--', label=f'Front {FRONT_YEAR}'),
                Patch(facecolor='#c6e2f5', edgecolor='grey', label='Glacier polygon')]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=10)

    x0, y0, x1, y1 = unary_union([polygon, *glacier.geometry]).bounds
    ax.set_xlim(x0 - 50, x1 + 50)
    ax.set_ylim(y0 - 50, y1 + 50)
    ax.set_aspect('equal')
    ax.set_axis_off()
    ax.set_title(f"{area_label(area_name)} — where the terrain model does not match the vegetation ({resolution} m)\n"
                 "Out-of-fold probabilities, relative scale (balanced samples)", fontsize=12)
    fig.savefig(fig_folder / f"{area_name}_terrain_mismatch_{resolution}m.png", bbox_inches='tight', dpi=150)
    plt.close(fig)


def plot_vegetation(table):
    wide = table.pivot(index="Area", columns="Zone", values="Vegetation 1 m (%)")[[AFTER, BEFORE]]
    x = np.arange(len(wide))
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(wide) + 3), 5))
    for offset, zone in ((-0.2, AFTER), (0.2, BEFORE)):
        bars = ax.bar(x + offset, wide[zone], width=0.4, color=ZONE_COLORS[zone], label=zone)
        ax.bar_label(bars, fmt='%.0f', fontsize=9)
    ax.set_xticks(x, wide.index, rotation=45 if len(wide) > 3 else 0, ha='right' if len(wide) > 3 else 'center')
    ax.set_ylabel("Predicted vegetation, 1 m (% of zone)")
    ax.set_title(f"Vegetation on either side of the {FRONT_YEAR} glacier front")
    ax.margins(y=0.12)
    ax.legend()
    fig.savefig(fig_folder / "front_zones_vegetation.png", bbox_inches='tight', dpi=150)
    plt.close(fig)


rows, all_bins = [], []
for area_name in sorted(selected, key=area_label):
    print(f"\nProcessing {area_name}")
    polygon = study_areas[study_areas["Glacier_na"] == area_name].geometry.make_valid().union_all()
    zones = make_zones(area_name, polygon)
    if zones is None:
        continue
    plot_zone_map(area_name, polygon, zones)
    area_bins = {}    # resolution -> rows of the probability-group comparison
    area_rows = []
    oof_rows = {}     # resolution -> one row of OOF results per zone
    for zone, geometry in zones.items():
        row = {"Area": area_label(area_name), "Zone": zone,
               "Zone area (km²)": round(geometry.area / 1e6, 3),
               "Share of study area (%)": round(100 * geometry.area / polygon.area, 1)}
        row.update(vegetation_stats(area_name, geometry))
        area_rows.append(dict(row))
        for resolution in RESOLUTIONS:
            cells = oof_cells(area_name, geometry, resolution)
            if cells is not None:
                stats = residual_stats(cells, resolution)
                row.update(stats)
                oof_rows.setdefault(resolution, []).append({"Area": area_label(area_name), "Zone": zone, **stats})
                area_bins.setdefault(resolution, []).extend(bin_rows(area_name, zone, cells, resolution))
        rows.append(row)                  # everything together, for the printed table and figure
    plot_vegetation_map(area_name, polygon, zones,
                        {r["Zone"]: r["Vegetation 1 m (%)"] for r in area_rows if "Vegetation 1 m (%)" in r})
    for resolution, bins in area_bins.items():
        plot_probability_bins(area_name, pd.DataFrame(bins), resolution)
        map_potential(area_name, polygon, zones, resolution)
        if resolution in MISMATCH_RESOLUTIONS:
            map_mismatch(area_name, polygon, zones, resolution)
        all_bins.extend(bins)

    # data outputs of this area: zones and 1 m vegetation in the 1 m folder ...
    folder = area_folder(area_name)
    pd.DataFrame(area_rows).to_csv(folder / f"{area_name}_front_zones_stats.csv", index=False, encoding="utf-8-sig")
    gpd.GeoDataFrame({"Glacier_na": area_name, "Zone": list(zones)}, geometry=list(zones.values()),
                     crs=study_areas.crs).to_file(folder / f"{area_name}_front_zones_{FRONT_YEAR}.shp")
    print(f"  Data saved in {folder}")
    # ... and the OOF results in the folder of their resolution
    for resolution, bins in area_bins.items():
        folder = area_folder(area_name, resolution)
        pd.DataFrame(oof_rows[resolution]).to_csv(
            folder / f"{area_name}_front_zones_oof_stats_{resolution}m.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(bins).to_csv(
            folder / f"{area_name}_front_zones_probability_bins_{resolution}m.csv", index=False, encoding="utf-8-sig")
        print(f"  {resolution} m results saved in {folder}")

if not rows:
    raise SystemExit("No zones were created.")

table = pd.DataFrame(rows)
if "Vegetation 1 m (%)" in table:
    plot_vegetation(table)

print()
print(table.set_index(["Area", "Zone"]).T.to_string())
if all_bins:
    print()
    print(pd.DataFrame(all_bins).to_string(index=False))
print(f"\nFigures saved in {fig_folder}")
