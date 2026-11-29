"""Project SlopeWatch appearance observations and summarize measured change within them."""
import numpy as np
from . import dem


UNKNOWN = 255
CLASSES = {
    0: "other",
    1: "gully",
    2: "collapse_candidate",
    3: "protection",
    4: "unprotected_reference",
    UNKNOWN: "unclassified",
}
N_CLASSES = 5


def rasterize(points, labels, views, elevation, roi, cfg):
    """Require a strict majority inside each camera view and then across views."""
    shape, keep, cells = dem.grid_samples(points, roi, cfg["cell"], cfg["z_gate"])
    labels, views = labels[keep], views[keep]
    observed = labels != UNKNOWN
    labels, views, cells = labels[observed], views[observed], cells[observed]
    n_cells = elevation.size
    votes = np.zeros((n_cells, N_CLASSES), dtype=np.int32)
    for view in np.unique(views):
        own = views == view
        counts = np.bincount(cells[own] * N_CLASSES + labels[own], minlength=n_cells * N_CLASSES)
        counts = counts.reshape(n_cells, N_CLASSES)
        winner = counts.argmax(axis=1)
        won = np.flatnonzero(2 * counts.max(axis=1) > counts.sum(axis=1))
        votes[won, winner[won]] += 1
    decided = 2 * votes.max(axis=1) > votes.sum(axis=1)
    decided &= np.isfinite(elevation).ravel()
    output = np.full(n_cells, UNKNOWN, dtype=np.uint8)
    output[decided] = votes[decided].argmax(axis=1)
    return output.reshape(shape)


def summarize(cmp, labels, cell):
    valid, diff = cmp["valid"], cmp["diff"]
    cell_area = cell ** 2
    by_class = {}
    for class_id, name in CLASSES.items():
        area = valid & (labels == class_id)
        by_class[name] = {"area_m2": float(area.sum() * cell_area),
                          "erosion_L": float((-diff[area & cmp["ero"]]).sum() * cell_area * 1000),
                          "deposition_L": float(diff[area & cmp["dep"]].sum() * cell_area * 1000)}
    return {"classified_coverage_pct": float(100 * (valid & (labels != UNKNOWN)).sum() / max(1, valid.sum())),
            "by_class": by_class}
