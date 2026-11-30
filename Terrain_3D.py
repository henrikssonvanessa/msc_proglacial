#!/usr/bin/env python
# coding: utf-8
"""
3D terrain figures of the study areas: the DEM as a surface, coloured by elevation.

Saved in {paths.outputs_1m}/Figures/Terrain_3D/:
  {area}_terrain_3d.png     one figure per study area
  terrain_3d_all_areas.png  overview with all areas
  {area}_terrain_3d.html    interactive version of each area (plotly): rotate, zoom and hover
                            to read east / north / elevation. Open it in a browser. It starts at
                            true scale with north at the top; the dropdown above the plot sets a
                            vertical exaggeration (1x-5x) to study the relief. The plotly
                            library is saved once next to the files (plotly.min.js), so the
                            HTML files work offline but must stay in this folder.
                            Set INTERACTIVE = False below to skip them.

The surface is drawn at true scale (no vertical exaggeration: the box has the same metres
per unit on all three axes), so the foreland looks as flat as it is. Hillshading is added
to the colours so the relief can still be seen; it does not change the geometry. Each area has
its own colour scale (elevation, m a.s.l.). All figures are oriented with north at the top
(the camera looks north from the south, marked with an N arrow).

The elevations are the 1 m DEM clipped to the study area ({area}_DEM_clip.tif from
Variable_calculation.py), averaged to TARGET_CELL_M cells to keep the figure light. A
cell is kept only if at least MIN_VALID_FRACTION of its 1 m cells are valid, which keeps the
polygon edge tidy. The DEM is derived from DSM tiles, so elevations include any surface
features the DSM captures.

Areas are selected as in the other scripts (study_areas.exclude_indices / only in config.yaml).

Requires: rasterio, geopandas, numpy, matplotlib, PyYAML, plotly (for the interactive files)
"""

import os
import warnings
from pathlib import Path

import numpy as np
import geopandas as gpd
import rasterio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, Normalize
from matplotlib.cm import ScalarMappable

from config_utils import load_config

cfg = load_config()
os.chdir(cfg.paths.base_dir)
print(os.getcwd())

# ── CONFIG ────────────────────────────────────────────────────────────────────
TARGET_CELL_M    = 10     # metres; the 1 m DEM is averaged to cells of about this size
MIN_VALID_FRACTION = 0.5  # a coarse cell needs at least this share of valid 1 m cells
VIEW_ELEV        = 40     # camera elevation angle, degrees
VIEW_AZIM        = -90    # camera azimuth; -90 = camera south of the area looking north (north at the top)
CMAP             = 'terrain'
N_COLS           = 4      # columns in the overview figure
INTERACTIVE      = True   # also write an interactive HTML file per area (plotly)
EXAGGERATIONS    = [1, 2, 3, 5]   # vertical exaggerations offered in the interactive dropdown
DISPLAY_NAMES    = vars(cfg.display_names)   # area names with Swedish characters, for titles
# ─────────────────────────────────────────────────────────────────────────────

study_areas = gpd.read_file(cfg.paths.outlines_shp)
study_areas = study_areas.drop(index=cfg.study_areas.exclude_indices)
if cfg.study_areas.only:
    study_areas = study_areas[study_areas["Glacier_na"].isin(cfg.study_areas.only)]

out_folder = Path(cfg.paths.outputs_1m) / "Figures" / "Terrain_3D"
out_folder.mkdir(parents=True, exist_ok=True)


def area_label(name):
    return DISPLAY_NAMES.get(name, name.replace("_", " "))


def load_terrain(area_name):
    """
    Coarse DEM of the study area: (x, y, z, cell size) with x/y in metres from the south-west
    corner and z in m a.s.l. (NaN outside the area). None if the DEM is missing.
    """
    path = Path(cfg.paths.outputs_1m) / area_name / "Geodiversity" / f"{area_name}_DEM_clip.tif"
    if not path.exists():
        print(f"  ⚠ {area_name}: {path.name} not found — skipping")
        return None
    with rasterio.open(path) as src:
        arr = src.read(1).astype(float)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        res = src.res[0]
    arr[np.abs(arr) > 1e30] = np.nan

    # average to coarser cells (block mean over the valid cells)
    f = max(1, int(round(TARGET_CELL_M / res)))
    h, w = (arr.shape[0] // f) * f, (arr.shape[1] // f) * f
    blocks = arr[:h, :w].reshape(h // f, f, w // f, f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        z = np.nanmean(blocks, axis=(1, 3))
    z[np.isfinite(blocks).mean(axis=(1, 3)) < MIN_VALID_FRACTION] = np.nan
    if not np.isfinite(z).any():
        print(f"  ⚠ {area_name}: DEM has no valid pixels — skipping")
        return None

    # crop to the valid cells
    rows, cols = np.flatnonzero(np.isfinite(z).any(axis=1)), np.flatnonzero(np.isfinite(z).any(axis=0))
    z = z[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]

    cell = res * f
    x = (np.arange(z.shape[1]) + 0.5) * cell
    y = (z.shape[0] - np.arange(z.shape[0]) - 0.5) * cell        # row 0 is north
    xx, yy = np.meshgrid(x, y)
    return xx, yy, z, cell


def draw_terrain(ax, area_name, terrain, colorbar_fig=None, compact=False):
    xx, yy, z, cell = terrain
    norm = Normalize(vmin=np.nanmin(z), vmax=np.nanmax(z))

    # hillshaded colours (LightSource expects row 0 = south, so flip the north-up array)
    shade = LightSource(azdeg=315, altdeg=45)
    z_filled = np.where(np.isfinite(z), z, np.nanmin(z))
    rgb = np.flipud(shade.shade(np.flipud(z_filled), cmap=plt.get_cmap(CMAP), norm=norm,
                                blend_mode='soft', vert_exag=1, dx=cell, dy=cell))
    rgb[~np.isfinite(z)] = np.nan

    ax.plot_surface(xx, yy, np.ma.masked_invalid(z), facecolors=rgb, rstride=1, cstride=1,
                    linewidth=0, antialiased=False, shade=False)

    # true scale: same metres per unit on all axes
    x_range, y_range = np.ptp(xx), np.ptp(yy)
    z_range = max(np.nanmax(z) - np.nanmin(z), 1.0)
    ax.set_xlim(0, x_range + cell)
    ax.set_ylim(0, y_range + cell)
    ax.set_zlim(np.nanmin(z), np.nanmin(z) + z_range)
    ax.set_box_aspect((x_range + cell, y_range + cell, z_range), zoom=1.15)
    ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)

    ax.set_title(area_label(area_name), fontsize=15, fontweight='bold')
    ax.text2D(0.04, 0.88, "N\n↑", transform=ax.transAxes, ha='center', fontsize=14, fontweight='bold')
    ax.set_xlabel("East (m)", labelpad=-2)
    ax.set_ylabel("North (m)", labelpad=-2)
    ax.set_zlabel("" if compact else "Elevation (m a.s.l.)", labelpad=4)
    ax.tick_params(labelsize=8)
    if compact:                       # the colour bar gives the elevation; z ticks would overlap
        ax.set_zticks([])
    if colorbar_fig is not None:
        colorbar_fig.colorbar(ScalarMappable(norm=norm, cmap=CMAP), ax=ax, shrink=0.5, pad=0.08,
                              label="Elevation (m a.s.l.)")


def write_interactive(area_name, terrain, path):
    """Interactive plotly surface of one area: true scale by default, hover for coordinates."""
    xx, yy, z, cell = terrain
    x = xx[0]
    y = yy[:, 0][::-1]                    # south to north
    z = np.round(z[::-1], 1)              # rows flipped to match

    x_range, y_range = x.max() - x.min() + cell, y.max() - y.min() + cell
    z_range = max(np.nanmax(z) - np.nanmin(z), 1.0)

    def aspect(exaggeration):
        longest = max(x_range, y_range)
        return dict(x=x_range / longest, y=y_range / longest, z=z_range * exaggeration / longest)

    cmap = plt.get_cmap(CMAP)
    colorscale = [[v, "rgb({},{},{})".format(*(int(255 * c) for c in cmap(v)[:3]))]
                  for v in np.linspace(0, 1, 11)]

    fig = go.Figure(go.Surface(
        x=x, y=y, z=z, surfacecolor=z, colorscale=colorscale,
        cmin=float(np.nanmin(z)), cmax=float(np.nanmax(z)),
        colorbar=dict(title="Elevation (m a.s.l.)"),
        lighting=dict(ambient=0.55, diffuse=0.9, specular=0.05, roughness=0.9),
        lightposition=dict(x=-1000, y=1000, z=1000),         # light from the north-west
        hovertemplate="East %{x:.0f} m<br>North %{y:.0f} m<br>Elevation %{z:.0f} m<extra></extra>"))

    fig.update_layout(
        title=f"{area_label(area_name)} — terrain (north at the top at the start; true scale unless the "
              f"dropdown is changed)",
        scene=dict(aspectmode='manual', aspectratio=aspect(1),
                   xaxis_title="East (m)", yaxis_title="North (m)", zaxis_title="Elevation (m a.s.l.)",
                   camera=dict(eye=dict(x=0, y=-1.6, z=1.1))),    # camera south of the area, looking north
        updatemenus=[dict(
            type='dropdown', x=0.0, y=1.08, xanchor='left', direction='down',
            buttons=[dict(label=f"Vertical exaggeration {e}x", method='relayout',
                          args=[{'scene.aspectratio': aspect(e)}]) for e in EXAGGERATIONS])],
        margin=dict(l=0, r=0, t=70, b=0))
    fig.write_html(path, include_plotlyjs='directory')


if INTERACTIVE:
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("plotly is not installed — skipping the interactive HTML files (set INTERACTIVE = False to hide this).")
        INTERACTIVE = False

terrains = {}
for area_name in sorted(study_areas["Glacier_na"], key=area_label):
    print(f"Processing {area_name}")
    terrain = load_terrain(area_name)
    if terrain is None:
        continue
    terrains[area_name] = terrain

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection='3d')
    draw_terrain(ax, area_name, terrain, colorbar_fig=fig)
    fig.suptitle("Terrain (true scale, no vertical exaggeration)", fontsize=11)
    plt.savefig(out_folder / f"{area_name}_terrain_3d.png", bbox_inches='tight', dpi=150)
    plt.close()
    if INTERACTIVE:
        write_interactive(area_name, terrain, out_folder / f"{area_name}_terrain_3d.html")

if terrains:
    n_rows = int(np.ceil(len(terrains) / N_COLS))
    fig = plt.figure(figsize=(5.5 * min(N_COLS, len(terrains)), 4.5 * n_rows))
    for i, (area_name, terrain) in enumerate(terrains.items()):
        ax = fig.add_subplot(n_rows, min(N_COLS, len(terrains)), i + 1, projection='3d')
        draw_terrain(ax, area_name, terrain, colorbar_fig=fig, compact=True)
    fig.suptitle("Terrain of the study areas (true scale, no vertical exaggeration; "
                 "each area has its own elevation scale, hillshaded)", fontsize=15, y=0.995)
    plt.savefig(out_folder / "terrain_3d_all_areas.png", bbox_inches='tight', dpi=130)
    plt.close()
    print(f"\nSaved {len(terrains)} figures and the overview in {out_folder}")
