import copy

# All lengths in metres. "board frame" = the physical frame defined by the ArUco marker layout.
DEFAULT_CONFIG = {
    "marker_dict": "DICT_4X4_50",
    "marker_size": 0.06,          # printed marker side length (m)
    "markers": {},                # id(str) -> [x, y, z] marker CENTER in board frame (m), z up
    "crop_xy": None,              # [xmin, xmax, ymin, ymax] in board frame; None = bbox of marker centers
    "roi": None,                  # [x0, x1, y0, y1] in slope frame; None = auto from baseline
    "roi_margin": 0.03,           # shrink auto ROI to avoid ragged edges (m)
    "cell": 0.005,                # DEM cell size (m). Use 0.01 for VGGT-quality clouds
    "min_pts": 2,                 # min points per DEM cell
    "dem_stat": "median",         # per-cell statistic: median (robust to flying points) | mean
    "plane_gate": 0.05,           # RANSAC inlier distance for slope plane (m)
    "z_gate": 0.10,               # drop points farther than this from the slope plane (m)
    "k_sigma": 3.0,               # change threshold = k * robust noise
    "min_thr": 0.003,             # absolute floor for change threshold (m)
    "min_region_area": 0.0004,    # drop change regions smaller than this (m^2)
    "gully_min_len": 0.08,        # m
    "gully_min_aspect": 3.0,      # length / mean width
    "collapse_k": 4.0,            # compact region deeper than collapse_k * detection threshold = local collapse
    "collapse_min_depth": 0.008,  # ... and never shallower than this (m)
    "collapse_edge_margin": 0.0,  # skip collapses closer than this to an invalid cell (m). >0 kills frame-edge false hits
    "collapse_min_contrast": 0.0, # require a collapse to be this much deeper than its surrounding ring (m)
    "collapse_ring_k": 0.0,       # ... and deeper than this many robust sigmas of that ring
    "collapse_ring_width": 0.03,  # ring width around a candidate collapse (m)
    "roi_from_markers": True,     # ROI = area enclosed by the markers (else: auto from the baseline cloud)
    "zones": [],                  # [{"name":..., "box":[fx0,fx1,fy0,fy1], "control":bool}] fractions of ROI
    "trust_rmse_ratio": 1.0,      # warn when marker-alignment RMSE > ratio * detection threshold
    "icp_refine": True,           # trimmed-ICP polish to the baseline after marker alignment
    "register_mode": "nonrigid",  # off | stable (plane fit on stable zone) | nonrigid (polynomial drift surface)
    "drift_degree": 3,            # polynomial degree for nonrigid mode
    "stable_boxes": None,         # optional operator-chosen stable zones [[fx0,fx1,fy0,fy1],...] (fractions of ROI)
    "external_mask": None,        # optional PNG class mask on the DEM grid (e.g. from SAM) replacing geometric classes
    "segmentation_model": None,   # optional local SlopeWatch ONNX model for photo reconstruction
}


def make_config(user=None):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if user:
        cfg.update(user)
    cfg["markers"] = {str(k): list(v) for k, v in cfg["markers"].items()}
    return cfg
