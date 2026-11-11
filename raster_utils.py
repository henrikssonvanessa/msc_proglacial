"""
Small raster helpers shared by the geodiversity scripts.

rasterio.warp does not load in the ArcGIS Pro conda environment (DLL error on
rasterio._warp), so rasters are matched to a reference grid here with plain
numpy. All rasters in this project share one CRS (SWEREF99 TM), so only the
cell positions have to be matched — no reprojection is done.
"""

import numpy as np


def align_to_grid(arr, src_transform, ref_shape, ref_transform, bilinear=False):
    """
    Resample a 2D float array onto a reference grid.

    Cells of the reference grid that fall outside the source array, or where the
    source has no data (NaN), become NaN.

    Parameters
    ----------
    arr           : ndarray    2D source array (NoData already set to NaN)
    src_transform : Affine     Transform of the source array
    ref_shape     : tuple      (height, width) of the reference grid
    ref_transform : Affine     Transform of the reference grid
    bilinear      : bool       False = nearest neighbour (categorical data),
                               True = bilinear (continuous data). Valid neighbours
                               are re-weighted, and a cell needs at least half of
                               its weight from valid cells, so NaN does not spread
                               when the two grids are already aligned.

    Returns
    -------
    ndarray  Float array of shape ref_shape
    """
    height, width = ref_shape
    src_h, src_w = arr.shape

    # Position of every reference cell centre in the source grid, in cell units
    # (0.0 = centre of the first source cell)
    x = ref_transform.c + (np.arange(width) + 0.5) * ref_transform.a
    y = ref_transform.f + (np.arange(height) + 0.5) * ref_transform.e
    col_f = (x - src_transform.c) / src_transform.a - 0.5
    row_f = (y - src_transform.f) / src_transform.e - 0.5

    if not bilinear:
        cols = np.floor(col_f + 0.5).astype(int)
        rows = np.floor(row_f + 0.5).astype(int)
        col_ok = (cols >= 0) & (cols < src_w)
        row_ok = (rows >= 0) & (rows < src_h)
        out = np.full(ref_shape, np.nan, dtype=float)
        out[np.ix_(row_ok, col_ok)] = arr[np.ix_(rows[row_ok], cols[col_ok])]
        return out

    c0, r0 = np.floor(col_f).astype(int), np.floor(row_f).astype(int)
    fx, fy = col_f - c0, row_f - r0
    weighted_sum = np.zeros(ref_shape, dtype=float)
    weight_sum = np.zeros(ref_shape, dtype=float)
    for dr, wr in ((0, 1 - fy), (1, fy)):
        for dc, wc in ((0, 1 - fx), (1, fx)):
            rows, cols = r0 + dr, c0 + dc
            row_ok = (rows >= 0) & (rows < src_h)
            col_ok = (cols >= 0) & (cols < src_w)
            vals = np.full(ref_shape, np.nan, dtype=float)
            vals[np.ix_(row_ok, col_ok)] = arr[np.ix_(rows[row_ok], cols[col_ok])]
            w = np.outer(wr, wc)
            ok = np.isfinite(vals) & (w > 0)
            weighted_sum[ok] += w[ok] * vals[ok]
            weight_sum[ok] += w[ok]
    return np.where(weight_sum >= 0.5, weighted_sum / np.maximum(weight_sum, 1e-12), np.nan)
