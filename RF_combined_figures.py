#!/usr/bin/env python
# coding: utf-8
"""
Combined figures across all study areas: variable-ranking heatmaps and partial dependence.

Reads the summary CSVs written by RF_block_test_auc.py and makes these figures
in {outputs}/Figures/:

  1. all_areas_rank_auc_heldout_{R}m.png
       Rank heatmap of permutation importance — mean decrease in ROC AUC when
       the variable is shuffled on held-out blocks (perm_importance_auc_heldout.csv)
  2. all_areas_rank_veg_recall_{R}m.png
       Rank heatmap of permutation importance — mean decrease in vegetation recall,
       computed on the refit model (perm_importance_veg_recall.csv)
  3. all_areas_pdp_{R}m.png
       Partial dependence of vegetation probability, one panel per variable, one thin
       line per study area plus a mean trend (pdp_curves.csv)
  4. all_areas_rank_difference_{R}m.png
       Difference between the two rank heatmaps: vegetation-recall rank minus held-out
       AUC rank. Positive = the variable ranks higher under held-out AUC, negative =
       higher under recall. Ranks are compared, not the importance values, because
       the two measures are in different units.
  5. all_areas_perm_importance_auc_heldout_{R}m.png
  6. all_areas_perm_importance_veg_recall_{R}m.png
       The importance values behind figures 1 and 2 (not only their ranks): mean importance
       per variable across all study areas, whiskers = SD across areas.
  7. {outputs_20m}/Figures/perm_importance_auc_heldout_1m_vs_20m.png
  8. {outputs_20m}/Figures/perm_importance_veg_recall_1m_vs_20m.png
       One panel per study area with the importance at 1 m and 20 m side by side (bars = mean,
       whiskers = SD: across folds for AUC, across permutation repeats for recall). Bars of a
       resolution with fewer than MIN_BLOCKS_FOR_CONFIDENCE blocks are hatched. These need the
       CSVs from both resolutions, so RF_block_test_auc.py must have been run for 1 m and 20 m.

The variables shown are whatever the CSVs contain, i.e. those used when
RF_block_test_auc.py was run (the features.use_* toggles in config.yaml). Re-run
RF_block_test_auc.py after changing the toggles so the CSVs match.

Areas with few spatial blocks (fewer than MIN_BLOCKS_FOR_CONFIDENCE, from the n_blocks
column of metrics_block_cv.csv) are marked to be interpreted with caution: an asterisk
and a footnote on the heatmaps, a dashed line on the PDP figure. With only a handful of
blocks, the block CV and the importance values are very uncertain. They are still
included in the rankings and in the mean trend.

Notes for the PDP figure:
  - Study areas cover different value ranges (e.g. elevation), so the curves have
    different lengths. The mean trend is only drawn where at least
    MIN_AREA_FRACTION_FOR_MEAN of the areas have data, to avoid jumpy tails
    where one or two areas determine the mean.
  - Because the samples are balanced 50/50, 0.5 is the neutral vegetation probability.

Requires: pandas, numpy, matplotlib, PyYAML
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from config_utils import load_config

cfg = load_config()
os.chdir(cfg.paths.base_dir)

# ── SETTINGS ──────────────────────────────────────────────────────────────────
RESOLUTION = 20                      # 1 or 20 — which outputs folder to read
MIN_AREA_FRACTION_FOR_MEAN = 0.5    # mean trend only where >= this fraction of areas have data
MIN_BLOCKS_FOR_CONFIDENCE = 10      # areas with fewer spatial blocks are marked "interpret with caution"
HEATMAP_FONT = ['Calibri', 'DejaVu Sans']
PDP_FONT     = ['Times New Roman', 'DejaVu Serif']
AREA_LINE_COLOR = '#f2b98d'
MEAN_LINE_COLOR = '#d62728'
BAR_COLOR = '#1f77b4'                                # combined importance bars
RESOLUTION_COLORS = {1: '#6a9bc9', 20: '#ffa940'}   # importance figures with both resolutions
# Importance figures: (summary CSV, name in titles, x label, short name in file names)
IMPORTANCE_MEASURES = [
    ("perm_importance_auc_heldout.csv", "ROC AUC (held-out blocks)",
     "Mean decrease in ROC AUC (held-out blocks)", "auc_heldout"),
    ("perm_importance_veg_recall.csv", "Vegetation Recall",
     "Mean decrease in vegetation recall", "veg_recall"),
]
# The outlines shapefile uses ASCII area names; restore the Swedish characters for the figures
DISPLAY_NAMES = vars(cfg.display_names)
# ─────────────────────────────────────────────────────────────────────────────


def area_label(name):
    return DISPLAY_NAMES.get(name, name.replace("_", " "))


def feature_label(name):
    return name.replace("_", " ")


def load_low_block_areas(csv_folder):
    """Areas with fewer than MIN_BLOCKS_FOR_CONFIDENCE spatial blocks (from metrics_block_cv.csv)."""
    path = csv_folder / "metrics_block_cv.csv"
    if not path.exists():
        print(f"{path.name} not found — no areas will be marked as low-confidence.")
        return frozenset()
    df = pd.read_csv(path)
    low = frozenset(df.loc[df['n_blocks'] < MIN_BLOCKS_FOR_CONFIDENCE, 'area'])
    if low:
        print(f"Marked as low-confidence (< {MIN_BLOCKS_FOR_CONFIDENCE} spatial blocks): "
              f"{', '.join(sorted(low))}")
    return low


def caution_note():
    return f"* Fewer than {MIN_BLOCKS_FOR_CONFIDENCE} spatial blocks — interpret with caution"


def load_ranks(csv_path):
    """Importance ranks from a summary CSV: rows = areas (alphabetical), columns = variables."""
    df = pd.read_csv(csv_path)
    mean_cols = [c for c in df.columns if c.endswith('_mean')]

    imp = df[mean_cols].copy()
    imp.columns = [c[:-len('_mean')] for c in mean_cols]
    imp.index = df['area']
    imp = imp.loc[sorted(imp.index, key=area_label)]           # areas alphabetical

    # Rank 1 = largest importance in that area; ties share the better rank
    return imp.rank(axis=1, ascending=False, method='min')


def plot_rank_heatmap(csv_path, title, out_path, low_block_areas=frozenset()):
    """Rank heatmap: rows = variables (best average rank first), columns = areas."""
    ranks = load_ranks(csv_path)
    order = ranks.mean(axis=0).sort_values().index.tolist()     # best average rank first
    ranks = ranks[order]

    data = ranks.T.values                                       # (n_features, n_areas)
    n_features, n_areas = data.shape

    cmap = plt.get_cmap('RdYlGn_r').copy()                      # rank 1 = green, worst = red
    cmap.set_bad(color='lightgrey')

    with plt.rc_context({'font.family': HEATMAP_FONT, 'font.size': 12}):
        fig, ax = plt.subplots(figsize=(max(6, n_areas * 0.6 + 1), max(5, n_features * 0.5 + 1)))
        im = ax.imshow(np.ma.masked_invalid(data), aspect='auto', cmap=cmap,
                       vmin=1, vmax=n_features)

        ax.set_xticks(range(n_areas))
        ax.set_xticklabels([area_label(a) + ('*' if a in low_block_areas else '')
                            for a in ranks.index], rotation=45, ha='right', fontsize=11)
        ax.set_yticks(range(n_features))
        ax.set_yticklabels([feature_label(f) for f in order], fontsize=11)
        ax.set_xlabel("Study area")
        ax.set_title(title)

        for row in range(n_features):
            for col in range(n_areas):
                val = data[row, col]
                ax.text(col, row, '–' if np.isnan(val) else str(int(val)),
                        ha='center', va='center', fontsize=10, color='black')

        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label("Rank (rank 1 = strongest predictor)")
        cbar.set_ticks(range(1, n_features + 1))
        cbar.ax.invert_yaxis()                                  # rank 1 at the top

        plt.tight_layout()
        if any(a in low_block_areas for a in ranks.index):
            fig.text(0.5, -0.02, caution_note(), ha='center', va='top', fontsize=10, style='italic')
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close()
    print(f"Saved {out_path.name}")


def plot_rank_difference(auc_csv, recall_csv, title, out_path, low_block_areas=frozenset()):
    """
    Difference between the two rank heatmaps: vegetation-recall rank minus held-out AUC rank.

    Positive (green) = the variable ranks higher under held-out AUC than under recall,
    negative (red) = higher under recall. Rows are in the same order as the AUC heatmap.
    """
    ranks_auc = load_ranks(auc_csv)
    order = ranks_auc.mean(axis=0).sort_values().index.tolist()
    diff = (load_ranks(recall_csv) - ranks_auc)[order]

    data = diff.T.values                                        # (n_features, n_areas)
    n_features, n_areas = data.shape
    vmax = max(1, int(np.nanmax(np.abs(data))))

    cmap = plt.get_cmap('RdYlGn').copy()                        # green = higher rank under AUC
    cmap.set_bad(color='lightgrey')

    with plt.rc_context({'font.family': HEATMAP_FONT, 'font.size': 12}):
        fig, ax = plt.subplots(figsize=(max(6, n_areas * 0.6 + 1), max(5, n_features * 0.5 + 1)))
        im = ax.imshow(np.ma.masked_invalid(data), aspect='auto', cmap=cmap, vmin=-vmax, vmax=vmax)

        ax.set_xticks(range(n_areas))
        ax.set_xticklabels([area_label(a) + ('*' if a in low_block_areas else '')
                            for a in diff.index], rotation=45, ha='right', fontsize=11)
        ax.set_yticks(range(n_features))
        ax.set_yticklabels([feature_label(f) for f in order], fontsize=11)
        ax.set_xlabel("Study area")
        ax.set_title(title)

        for row in range(n_features):
            for col in range(n_areas):
                val = data[row, col]
                ax.text(col, row, '–' if np.isnan(val) else f"{int(val):+d}" if val else "0",
                        ha='center', va='center', fontsize=10, color='black')

        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label("Rank difference (recall rank − AUC rank)\n"
                       "positive = ranks higher under held-out AUC")
        cbar.set_ticks(range(-vmax, vmax + 1))

        plt.tight_layout()
        if any(a in low_block_areas for a in diff.index):
            fig.text(0.5, -0.02, caution_note(), ha='center', va='top', fontsize=10, style='italic')
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close()
    print(f"Saved {out_path.name}")


def load_importance(csv_path):
    """Mean and SD of the importance per area (rows) and variable (columns) from a summary CSV."""
    df = pd.read_csv(csv_path).set_index('area')
    features = [c[:-len('_mean')] for c in df.columns if c.endswith('_mean')]
    means = df[[f'{f}_mean' for f in features]].set_axis(features, axis=1)
    stds = df[[f'{f}_std' for f in features]].set_axis(features, axis=1)
    return means, stds


def plot_importance_bars(csv_path, title, out_path, xlabel=""):
    """Mean importance per variable across all study areas (largest on top); whiskers = SD across areas."""
    means, _ = load_importance(csv_path)
    mean = means.mean(axis=0).sort_values(ascending=False)
    sd = means.std(axis=0)[mean.index]

    with plt.rc_context({'font.family': HEATMAP_FONT, 'font.size': 12}):
        fig, ax = plt.subplots(figsize=(9, max(4, len(mean) * 0.55 + 1.5)))
        ax.barh(range(len(mean)), mean.values, xerr=sd.values, color=BAR_COLOR,
                error_kw=dict(linewidth=1.5, capsize=4))
        ax.axvline(0, color='black', linestyle='--', linewidth=0.8)
        ax.set_yticks(range(len(mean)))
        ax.set_yticklabels([feature_label(f) for f in mean.index], fontsize=11)
        ax.set_ylim(len(mean) - 0.5, -0.5)                      # strongest variable on top
        ax.set_xlabel(xlabel)
        ax.set_title(f"{title}\n(mean ± SD across all study areas)")
        ax.grid(True, axis='x', linestyle='--', alpha=0.4)

        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close()
    print(f"Saved {out_path.name}")


def plot_importance_grid(importance, n_blocks, title, xlabel, out_path):
    """
    One panel per study area: permutation importance at 1 m and 20 m side by side.

    importance : {resolution: (means, stds)} from load_importance()
    n_blocks   : {resolution: Series of spatial blocks per area}; bars of a resolution with
                 fewer than MIN_BLOCKS_FOR_CONFIDENCE blocks are hatched
    """
    areas = sorted({a for means, _ in importance.values() for a in means.index}, key=area_label)
    features = sorted({f for means, _ in importance.values() for f in means.columns}, key=feature_label)
    resolutions = sorted(importance)
    bar_height = 0.38

    def is_low(res, area_name):
        blocks = n_blocks.get(res)
        return blocks is not None and area_name in blocks.index and blocks[area_name] < MIN_BLOCKS_FOR_CONFIDENCE

    n_cols = 4
    n_rows = int(np.ceil(len(areas) / n_cols))
    ypos = np.arange(len(features))

    with plt.rc_context({'font.family': HEATMAP_FONT, 'font.size': 12}):
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.4 * n_cols, 3.3 * n_rows), sharex=True)
        axes_flat = np.atleast_1d(axes).flatten()

        for ax, area_name in zip(axes_flat, areas):
            for k, res in enumerate(resolutions):
                means, stds = importance[res]
                if area_name not in means.index:
                    continue
                offset = (k - (len(resolutions) - 1) / 2) * bar_height
                ax.barh(ypos + offset, means.loc[area_name].reindex(features), height=bar_height,
                        xerr=stds.loc[area_name].reindex(features), color=RESOLUTION_COLORS[res],
                        edgecolor='white', hatch='//' if is_low(res, area_name) else None,
                        error_kw=dict(linewidth=1, capsize=1.5))
            ax.axvline(0, color='grey', linewidth=0.8)
            ax.set_yticks(ypos)
            ax.set_yticklabels([feature_label(f) for f in features], fontsize=9)
            ax.set_ylim(len(features) - 0.5, -0.5)              # first variable on top
            ax.set_title(area_label(area_name), fontweight='bold', fontsize=12)
            ax.grid(True, linestyle='--', alpha=0.4)

        for ax in axes_flat[len(areas):]:
            ax.set_visible(False)

        legend_handles = [Patch(facecolor=RESOLUTION_COLORS[res], label=f"{res} m") for res in resolutions]
        if any(is_low(res, a) for res in resolutions for a in areas):
            legend_handles.append(Patch(facecolor='lightgrey', edgecolor='white', hatch='//',
                                        label=f"Fewer than {MIN_BLOCKS_FOR_CONFIDENCE} spatial blocks "
                                              f"(interpret with caution)"))
        fig.suptitle(title, fontsize=15)
        fig.supxlabel(xlabel, y=0.04)
        fig.legend(handles=legend_handles, loc='lower center', ncol=len(legend_handles), fontsize=11,
                   bbox_to_anchor=(0.5, 0.0))
        plt.tight_layout(rect=(0, 0.06, 1, 0.97))
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close()
    print(f"Saved {out_path.name}")


def plot_pdp_overlay(csv_path, title, out_path, low_block_areas=frozenset()):
    """One panel per variable: thin line per area plus a mean trend where enough areas overlap."""
    df = pd.read_csv(csv_path)
    n_areas = df['area'].nunique()
    min_areas = max(1, int(np.ceil(MIN_AREA_FRACTION_FOR_MEAN * n_areas)))
    features = sorted(df['feature'].unique(), key=feature_label)

    n_cols = 3
    n_rows = int(np.ceil(len(features) / n_cols))

    with plt.rc_context({'font.family': PDP_FONT, 'font.size': 16}):
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.5 * n_cols, 5.2 * n_rows))
        axes_flat = np.atleast_1d(axes).flatten()

        for ax, feature in zip(axes_flat, features):
            sub = df[df['feature'] == feature]
            grid = np.linspace(sub['value'].min(), sub['value'].max(), 100)
            interpolated = []

            for area_name, curve in sub.groupby('area'):
                curve = curve.sort_values('value')
                ax.plot(curve['value'], curve['partial_dependence'],
                        color=AREA_LINE_COLOR, linewidth=1.0, alpha=0.85,
                        linestyle='--' if area_name in low_block_areas else '-')
                # onto a common grid; NaN outside this area's own value range
                interpolated.append(np.interp(grid, curve['value'], curve['partial_dependence'],
                                              left=np.nan, right=np.nan))

            interpolated = np.array(interpolated)
            n_covering = np.sum(~np.isnan(interpolated), axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                mean_curve = np.nanmean(interpolated, axis=0)
            mean_curve[n_covering < min_areas] = np.nan
            ax.plot(grid, mean_curve, color=MEAN_LINE_COLOR, linewidth=2.5)

            ax.set_title(feature_label(feature), fontweight='bold')
            ax.set_xlabel(feature_label(feature))
            ax.set_ylabel("Vegetation probability")
            ax.grid(True, linestyle='--', alpha=0.4)

        for ax in axes_flat[len(features):]:
            ax.set_visible(False)

        legend_handles = [
            Line2D([0], [0], color=AREA_LINE_COLOR, linewidth=1.5, label='Study areas'),
            Line2D([0], [0], color=MEAN_LINE_COLOR, linewidth=2.5,
                   label=f'Mean trend (where ≥ {min_areas} of {n_areas} areas overlap)'),
        ]
        if low_block_areas & set(df['area']):
            legend_handles.insert(1, Line2D([0], [0], color=AREA_LINE_COLOR, linewidth=1.5,
                                            linestyle='--',
                                            label=f'Area with < {MIN_BLOCKS_FOR_CONFIDENCE} spatial blocks '
                                                  f'(interpret with caution)'))
        fig.legend(handles=legend_handles, loc='lower center', ncol=len(legend_handles), fontsize=16,
                   bbox_to_anchor=(0.5, -0.01))
        fig.suptitle(title, fontsize=22, fontweight='bold')
        plt.tight_layout(rect=(0, 0.05, 1, 0.97))
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close()
    print(f"Saved {out_path.name}")


def main():
    csv_folder = Path(cfg.paths.outputs_1m if RESOLUTION == 1 else cfg.paths.outputs_20m)
    fig_folder = csv_folder / "Figures"
    fig_folder.mkdir(parents=True, exist_ok=True)
    r = f"{RESOLUTION}m"

    jobs = [
        (plot_rank_heatmap, "perm_importance_auc_heldout.csv",
         f"Variable Ranking {RESOLUTION} m — ROC AUC (held-out blocks)",
         f"all_areas_rank_auc_heldout_{r}.png"),
        (plot_rank_heatmap, "perm_importance_veg_recall.csv",
         f"Variable Ranking {RESOLUTION} m — Vegetation Recall",
         f"all_areas_rank_veg_recall_{r}.png"),
        (plot_pdp_overlay, "pdp_curves.csv",
         f"Partial Dependence of Vegetation Probability — All Study Areas ({r})",
         f"all_areas_pdp_{r}.png"),
    ]

    low_block_areas = load_low_block_areas(csv_folder)

    for plot_fn, csv_name, title, fig_name in jobs:
        csv_path = csv_folder / csv_name
        if not csv_path.exists():
            print(f"Skipping {fig_name} — {csv_path} not found (run RF_block_test_auc.py first).")
            continue
        plot_fn(csv_path, title, fig_folder / fig_name, low_block_areas)

    auc_csv, recall_csv = csv_folder / "perm_importance_auc_heldout.csv", csv_folder / "perm_importance_veg_recall.csv"
    if auc_csv.exists() and recall_csv.exists():
        plot_rank_difference(auc_csv, recall_csv,
                             f"Variable Ranking Difference {RESOLUTION} m — Recall vs. ROC AUC (held-out blocks)",
                             fig_folder / f"all_areas_rank_difference_{r}.png", low_block_areas)
    else:
        print(f"Skipping all_areas_rank_difference_{r}.png — needs both importance CSVs.")

    # Permutation importance values: all areas combined (this resolution), and one panel
    # per area with 1 m and 20 m side by side (reads both outputs folders, whatever RESOLUTION is)
    res_folders = {1: Path(cfg.paths.outputs_1m), 20: Path(cfg.paths.outputs_20m)}
    n_blocks = {res: pd.read_csv(folder / "metrics_block_cv.csv").set_index('area')['n_blocks']
                for res, folder in res_folders.items() if (folder / "metrics_block_cv.csv").exists()}

    for csv_name, name, xlabel, short in IMPORTANCE_MEASURES:
        if (csv_folder / csv_name).exists():
            plot_importance_bars(csv_folder / csv_name, f"Permutation Importance {RESOLUTION} m — {name}",
                                 fig_folder / f"all_areas_perm_importance_{short}_{r}.png", xlabel)

        importance = {res: load_importance(folder / csv_name) for res, folder in res_folders.items()
                      if (folder / csv_name).exists()}
        if len(importance) < 2:
            print(f"Skipping the 1 m vs 20 m figure for {name} — needs {csv_name} from both resolutions.")
            continue
        plot_importance_grid(importance, n_blocks, f"Permutation Importance — {name} — 1 m vs 20 m",
                             xlabel, res_folders[20] / "Figures" / f"perm_importance_{short}_1m_vs_20m.png")


if __name__ == "__main__":
    main()
