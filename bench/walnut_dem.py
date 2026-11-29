"""Reproduce the Walnut Gulch Run 1 GeoTIFF comparison with SlopeVision.

Source: Mary Nichols, https://doi.org/10.5281/zenodo.11478054 (CC BY 4.0).
Install optional readers: python -m pip install tifffile pyshp
"""

import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from matplotlib.path import Path as PolygonPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slopevision.change import compare
from slopevision.config import make_config


SOURCE = "https://doi.org/10.5281/zenodo.11478054"
RUN = "WalnutGulch_SoilBoxExperiments/Run1"


def read_dem(archive, epoch):
    from tifffile import TiffFile

    member = f"{RUN}/Run1_050216_{epoch}_DEM.tif"
    with TiffFile(BytesIO(archive.read(member))) as tif:
        page = tif.pages[0]
        scale = page.tags["ModelPixelScaleTag"].value
        tie = page.tags["ModelTiepointTag"].value
        nodata = float(page.tags["GDAL_NODATA"].value)
        dem = page.asarray().astype(float, copy=False)
    dem[(dem == nodata) | ~np.isfinite(dem)] = np.nan
    return dem, scale, tie


def run(archive):
    import shapefile

    before, scale, tie = read_dem(archive, 1)
    after, next_scale, next_tie = read_dem(archive, 2)
    if before.shape != after.shape or scale != next_scale or tie != next_tie:
        raise ValueError("The two DEMs must have the same grid and georeferencing.")
    dx, dy, _ = scale
    i, j, _, x_at_tie, y_at_tie, _ = tie
    rows, cols = np.indices(before.shape)
    xy = np.column_stack((
        (x_at_tie + (cols - i + 0.5) * dx).ravel(),
        (y_at_tie - (rows - j + 0.5) * dy).ravel(),
    ))
    member = f"{RUN}/PlotBoundary/Run1_PlotBoundary.shp"
    with shapefile.Reader(shp=BytesIO(archive.read(member))) as reader:
        boundary, = reader.shapes()
    if len(boundary.parts) != 1:
        raise ValueError("The Run 1 plot boundary must be one simple polygon.")
    inside = PolygonPath(boundary.points).contains_points(xy).reshape(before.shape)
    before[~inside] = after[~inside] = np.nan

    cfg = make_config({"cell": float(np.sqrt(dx * dy))})
    raw = compare(before, after, cfg, remove_global_offset=False)
    centered = compare(before, after, cfg)
    if not raw["valid"].any():
        raise ValueError("The two DEMs have no jointly valid cells inside the plot.")
    keys = ("thr_mm", "erosion_vol_L", "deposition_vol_L", "net_loss_L")
    return {
        "source": SOURCE,
        "run": "Run1_050216_1 → Run1_050216_2",
        "pixel_size_m": [dx, dy],
        "plot_overlap_pct": float(100 * raw["valid"].sum() / inside.sum()),
        "comparable_area_m2": raw["valid_area_m2"],
        "raw_median_change_mm": float(1000 * np.nanmedian(raw["diff"])),
        "raw_all_cell_net_loss_L": float(-1000 * dx * dy * np.nansum(raw["diff"])),
        "keep_global_offset": {key: raw[key] for key in keys},
        "subtract_median": {key: centered[key] for key in keys},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="WalnutGulch_SoilBoxExperiments.zip")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        print(json.dumps(run(archive), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
