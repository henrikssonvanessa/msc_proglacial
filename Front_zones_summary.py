#!/usr/bin/env python
# coding: utf-8
"""
One summary figure of the 1960 front zones for all study areas.

Reads the CSVs written by Front_zones_1960.py (run it first; nothing is recalculated here)
and saves {paths.outputs_1m}/Figures/Front_zones/front_zones_summary.png:

  Top     vegetation share of each zone (1 m predicted vegetation), and the AUC of the
          out-of-fold probability within each zone at 1 m and 20 m. An open AUC marker
          means the zone has fewer than MIN_COUNT vegetated cells (AUC very uncertain).
  Bottom  comparison at similar probability: vegetated share before minus after the front
          year within each out-of-fold probability group (percentage points). Orange =
          more vegetation on the older surface. "–" = fewer than MIN_COUNT cells in one of
          the zones, so the group is not compared.

The AUCs say how well the terrain model separates vegetated from non-vegetated cells within
a zone; they are not comparable with the block-CV AUC. Differences between the zones are not
due to age alone. At 20 m "vegetated" means at least low_res.veg_fraction_threshold cover,
so the size of the differences should not be compared between 1 m and 20 m.

Areas are selected as in the other scripts (study_areas.exclude_indices / only in
config.yaml); areas without Front_zones_1960.py results are left out.

Requires: geopandas, numpy, pandas, matplotlib, PyYAML
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

from config_utils import load_config

cfg = load_config()
os.chdir(cfg.paths.base_dir)
print(os.getcwd())

# ── CONFIG ────────────────────────────────────────────────────────────────────
FRONT_YEAR  = 1960
MIN_COUNT   = 30      # fewer cells in a probability group / vegetated cells in a zone = too few
AFTER  = f"Ice-free after {FRONT_YEAR}"
BEFORE = f"Ice-free before {FRONT_YEAR}"
ZONE_STYLE = {AFTER: dict(color='#6a9bc9', marker='o'), BEFORE: dict(color='#ffa940', marker='s')}
DIFF_COLORS = ['#2f6690', '#f0f0f0', '#e8870e']   # more vegetation after | no difference | before
DISPLAY_NAMES = vars(cfg.display_names)
# ─────────────────────────────────────────────────────────────────────────────

study_areas = gpd.read_file(cfg.paths.outlines_shp)
study_areas = study_areas.drop(index=cfg.study_areas.exclude_indices)
if cfg.study_areas.only:
    study_areas = study_areas[study_areas["Glacier_na"].isin(cfg.study_areas.only)]


def area_label(name):
    return DISPLAY_NAMES.get(name, name.replace("_", " "))


def read_area_csv(name, resolution, file_name):
    """A CSV from {outputs of the resolution}/{area}/Front_zones/, or None if it doesn't exist."""
    root = cfg.paths.outputs_1m if resolution == 1 else cfg.paths.outputs_20m
    path = Path(root) / name / "Front_zones" / f"{name}_front_zones_{file_name}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, encoding="utf-8-sig").assign(name=name)


def load(resolution, file_name):
    tables = [t for t in (read_area_csv(n, resolution, file_name) for n in areas) if t is not None]
    return pd.concat(tables, ignore_index=True) if tables else None


areas = sorted((n for n in study_areas["Glacier_na"] if read_area_csv(n, 1, "stats") is not None),
               key=area_label)
if not areas:
    raise SystemExit("No Front_zones_1960.py results found — run it first.")
print(f"{len(areas)} areas: {', '.join(areas)}")
rows = np.arange(len(areas))


def dumbbell(ax, values, uncertain=None):
    """One row per area: a marker per zone joined by a line. values/uncertain: area x zone tables."""
    values = values.reindex(areas)
    ax.hlines(rows, values.min(axis=1), values.max(axis=1), color='#b5b5b5', linewidth=1.5, zorder=1)
    for zone, style in ZONE_STYLE.items():
        for i, name in enumerate(areas):
            hollow = uncertain is not None and bool(uncertain.reindex(areas).loc[name, zone])
            ax.plot(values.loc[name, zone], i, linestyle='none', marker=style['marker'], markersize=9,
                    markerfacecolor='white' if hollow else style['color'],
                    markeredgecolor=style['color'], markeredgewidth=2, zorder=2)
    ax.set_ylim(len(areas) - 0.5, -0.5)
    ax.grid(True, axis='x', linestyle='--', alpha=0.4)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


fig = plt.figure(figsize=(17, 14))
grid = fig.add_gridspec(2, 12, height_ratios=[1, 1.05], hspace=0.36, wspace=0.9)
ax_veg = fig.add_subplot(grid[0, 0:4])
auc_axes = {1: fig.add_subplot(grid[0, 4:8]), 20: fig.add_subplot(grid[0, 8:12])}
diff_axes = {1: fig.add_subplot(grid[1, 0:6]), 20: fig.add_subplot(grid[1, 6:12])}

# ── Vegetation share per zone ────────────────────────────────────────────────
stats = load(1, "stats")
veg = stats.pivot(index="name", columns="Zone", values="Vegetation 1 m (%)")
dumbbell(ax_veg, veg)
for i, name in enumerate(areas):                       # value outside each end of the dumbbell
    pair = veg.loc[name]
    for zone, value in pair.items():
        is_left = value == pair.min()
        ax_veg.annotate(f"{value:.0f}", (value, i), xytext=(-9 if is_left else 9, 0),
                        textcoords='offset points', ha='right' if is_left else 'left', va='center', fontsize=9)
ax_veg.set_xlim(-6, veg.max().max() + 7)
ax_veg.set_xlabel("Predicted vegetation (% of zone)")
ax_veg.set_title(f"Vegetation share, 1 m\nhigher before {FRONT_YEAR} in "
                 f"{int((veg[BEFORE] > veg[AFTER]).sum())} of {len(veg)} areas", fontsize=12, fontweight='bold')
ax_veg.set_yticks(rows, [area_label(n) for n in areas], fontsize=11)

# ── AUC within each zone ─────────────────────────────────────────────────────
oof = {res: load(res, f"oof_stats_{res}m") for res in auc_axes}
all_auc = [t[f"OOF AUC within zone {res} m"] for res, t in oof.items() if t is not None]
auc_low = min(0.45, np.floor(pd.concat(all_auc).min() * 20) / 20) if all_auc else 0.45
for res, ax in auc_axes.items():
    table = oof[res]
    ax.set_yticks(rows, [''] * len(areas))
    if table is None:
        ax.set_title(f"AUC within zone, {res} m\nno results", fontsize=12, fontweight='bold')
        ax.set_axis_off()
        continue
    table = table.assign(veg_cells=(table[f"Observed veg {res} m (%)"] / 100
                                    * table[f"Cells with residual {res} m"]).round())
    auc = table.pivot(index="name", columns="Zone", values=f"OOF AUC within zone {res} m")
    few = table.pivot(index="name", columns="Zone", values="veg_cells") < MIN_COUNT
    dumbbell(ax, auc, uncertain=few)
    ax.axvline(0.5, color='black', linestyle=':', linewidth=1)
    ax.set_xlim(auc_low, 1.0)
    ax.set_xlabel("AUC (dotted line = chance)")
    both = auc.dropna()
    ax.set_title(f"AUC within zone, {res} m\nhigher after {FRONT_YEAR} in "
                 f"{int((both[AFTER] > both[BEFORE]).sum())} of {len(both)} areas", fontsize=12, fontweight='bold')

# ── Comparison at similar probability ────────────────────────────────────────
differences = {}
for res in diff_axes:
    bins = load(res, f"probability_bins_{res}m")
    if bins is None:
        continue
    wide = bins.pivot(index=["name", "OOF probability"], columns="Zone", values=["Cells", "Vegetated (%)"])
    comparable = (wide["Cells"][AFTER] >= MIN_COUNT) & (wide["Cells"][BEFORE] >= MIN_COUNT)
    diff = (wide["Vegetated (%)"][BEFORE] - wide["Vegetated (%)"][AFTER]).where(comparable)
    differences[res] = diff.unstack("OOF probability").reindex(areas)

limit = max((np.nanmax(np.abs(d.to_numpy(dtype=float))) for d in differences.values()), default=10)
norm = Normalize(vmin=-np.ceil(limit / 10) * 10, vmax=np.ceil(limit / 10) * 10)
cmap = LinearSegmentedColormap.from_list("zone_difference", DIFF_COLORS)

for res, ax in diff_axes.items():
    if res not in differences:
        ax.set_title(f"At similar probability, {res} m\nno results", fontsize=12, fontweight='bold')
        ax.set_axis_off()
        continue
    table = differences[res]
    data = table.to_numpy(dtype=float)
    rgba = cmap(norm(data))
    rgba[np.isnan(data)] = (1, 1, 1, 1)
    ax.imshow(rgba, aspect='auto')
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data[i, j]
            if np.isnan(value):
                text, color = '–', '#777777'
            else:
                text = "0" if value == 0 else f"{value:+.1f}" if abs(value) < 1 else f"{value:+.0f}"
                color = 'white' if value < -0.45 * norm.vmax else 'black'
            ax.text(j, i, text, ha='center', va='center', fontsize=10, color=color)
    ax.set_xticks(range(data.shape[1]), table.columns, fontsize=10)
    ax.set_xticks(np.arange(-0.5, data.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, data.shape[0]), minor=True)
    ax.grid(which='minor', color='white', linewidth=2)          # gap between cells
    ax.tick_params(which='minor', length=0)
    ax.tick_params(which='major', axis='y', length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_yticks(rows, [area_label(n) for n in areas] if res == 1 else [''] * len(areas), fontsize=11)
    ax.set_xlabel("Out-of-fold probability group")
    compared = data[~np.isnan(data)]
    ax.set_title(f"At similar probability, {res} m\nmore vegetation before {FRONT_YEAR} in "
                 f"{int((compared > 0).sum())} of {compared.size} compared groups", fontsize=12, fontweight='bold')

if differences:
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=list(diff_axes.values()), orientation='horizontal',
                       fraction=0.045, pad=0.12, aspect=50)
    bar.set_label(f"Vegetated share before minus after {FRONT_YEAR} (percentage points)", fontsize=11)

handles = [Line2D([0], [0], linestyle='none', markersize=10, marker=s['marker'], markerfacecolor=s['color'],
                  markeredgecolor=s['color'], label=zone) for zone, s in ZONE_STYLE.items()]
handles.append(Line2D([0], [0], linestyle='none', markersize=10, marker='o', markerfacecolor='white',
                      markeredgecolor='#555555', markeredgewidth=2,
                      label=f"AUC: fewer than {MIN_COUNT} vegetated cells"))
fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.945), ncol=3, fontsize=11, frameon=False)
fig.suptitle(f"Proglacial areas split by the {FRONT_YEAR} glacier front", fontsize=17, fontweight='bold', y=0.975)
fig.text(0.5, 0.045, f"–  = fewer than {MIN_COUNT} cells in one of the zones (not compared). "
         "Probabilities are relative (balanced samples).", ha='center', fontsize=10, style='italic')

out_path = Path(cfg.paths.outputs_1m) / "Figures" / "Front_zones" / "front_zones_summary.png"
out_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out_path, bbox_inches='tight', dpi=150)
plt.close(fig)
print(f"Saved {out_path}")
