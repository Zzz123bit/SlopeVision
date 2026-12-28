"""Display-only terrain meshing and orthotexturing from organized VGGT point maps.

The measurement pipeline and PLY export use the original points. A surface is
only appropriate for a single-valued patch, never a substitute for a full cloud.
"""
import base64
import io

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .photos import read_rgb
from .recon import vggt_original_xy


def _terrain_frame(points):
    # In markerless mode estimate the dominant plane independently of how the
    # phone was held. Do not flatten volumes or enclosed scenes into a DEM.
    p = points[::max(1, len(points) // 30000)]
    center = np.median(p, axis=0)
    p = p - center
    p = p[np.linalg.norm(p, axis=1) <= np.percentile(np.linalg.norm(p, axis=1), 95)]
    _, spread, axes = np.linalg.svd(p, full_matrices=False)
    if spread[1] < 1e-7 or spread[2] > .55 * spread[1]:
        return None
    return center, axes.T


def _grid_heights(x, y, z, shape):
    """Bin robust heights and remove isolated spikes without bridging gaps."""
    h, w = shape
    ids = np.rint(y).astype(int) * w + np.rint(x).astype(int)
    order = np.lexsort((z, ids))
    starts = np.r_[0, np.flatnonzero(np.diff(ids[order])) + 1]
    counts = np.diff(np.r_[starts, len(order)])
    zgrid = np.zeros(h * w, np.float32)
    valid = np.zeros(h * w, bool)
    cells = ids[order[starts]]
    zgrid[cells] = z[order[starts + counts // 2]]
    valid[cells] = True
    zgrid, valid = zgrid.reshape(shape), valid.reshape(shape)
    # Give boundary filters a well-defined neighbour, without marking empty
    # cells as observed. No triangle will be created across a hole.
    nearest = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    filled = zgrid[tuple(nearest)]
    median = ndi.median_filter(filled, 3)
    valid &= np.abs(median - filled) < 4
    valid = ndi.binary_opening(valid, iterations=1)
    height = cv2.bilateralFilter(median, 5, 1.5, 1.1)
    return height, valid


def _connected_surface(heights, valid, dominant_only):
    """Drop detached slivers, counting only edges with continuous depth."""
    grid = np.arange(valid.size).reshape(valid.shape)
    a = np.concatenate([grid[:-1].ravel(), grid[:, :-1].ravel()])
    b = np.concatenate([grid[1:].ravel(), grid[:, 1:].ravel()])
    use = valid.flat[a] & valid.flat[b] & (np.abs(heights.flat[a] - heights.flat[b]) < 2.5)
    graph = coo_matrix((np.ones(use.sum(), np.uint8), (a[use], b[use])), shape=(valid.size, valid.size))
    _, groups = connected_components(graph, directed=False)
    sizes = np.bincount(groups)
    threshold = sizes.max() if dominant_only else max(16, .01 * sizes.max())
    return valid & (sizes[groups].reshape(valid.shape) >= threshold)


def _atlas(views, view_id, pixel, x, y, z, conf, heights, valid):
    """Inverse-map each grid node to the original, upright photo, then choose
    one locally consistent view per patch to retain fine texture without ghosting.
    """
    h, w = heights.shape
    ih, iw = views["valid"].shape[1:]
    u, v = pixel % iw, pixel // iw
    ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
    close = np.abs(z - heights[iy, ix]) < 3.5
    best = np.zeros((h, w), np.float32)
    winner = np.full((h, w), -1, np.int16)
    maps = {}
    for i in np.unique(view_id):
        take = (view_id == i) & close
        if take.sum() < 16:
            continue
        # Bilinear splats, then a normalized filter for subpixel registration.
        xx, yy = x[take], y[take]
        uu, vv = u[take], v[take]
        border = np.minimum(np.minimum(uu, iw-1-uu), np.minimum(vv, ih-1-vv))
        weight = conf[take] * np.clip(border / (min(ih, iw) * .1), .05, 1)
        planes = np.zeros((3, h * w), np.float32)
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            a, b = xx.astype(int) + dx, yy.astype(int) + dy
            ids = np.minimum(b, h-1) * w + np.minimum(a, w-1)
            wt = weight * (1 - np.abs(a - xx)) * (1 - np.abs(b - yy))
            for plane, values in zip(planes, (wt, wt*uu, wt*vv)):
                plane += np.bincount(ids, values, minlength=h*w)
        mass, su, sv = (cv2.GaussianBlur(p.reshape(h, w), (7, 7), 1.15) for p in planes)
        # Prefer views with sharp local detail. Avoid selecting a grazing
        # angle just because many pixels pile up on one steep edge.
        denom = np.maximum(mass, 1e-8)
        mx, my = su / denom, sv / denom
        sharp = read_rgb(views["files"][i])
        sharp.thumbnail((1024, 1024))
        gray = np.asarray(sharp.convert("L"))
        detail = cv2.GaussianBlur(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), (0, 0), 8)
        sx, sy = vggt_original_xy(mx, my, *sharp.size, views["in_hw"], (ih, iw))
        detail = cv2.remap(detail, sx, sy, cv2.INTER_LINEAR)
        score = cv2.GaussianBlur(np.sqrt(mass) * (detail + 2), (0, 0), 6) * (mass > .03)
        better = score > best
        winner[better] = i
        best[better] = score[better]
        maps[i] = (mx, my, mass)

    valid &= winner >= 0
    scale = max(1, min(6, 2048 // max(h, w)))
    size = (w * scale, h * scale)
    atlas = np.zeros((size[1], size[0], 3), np.float32)
    total = np.zeros(atlas.shape[:2], np.float32)
    for i in np.unique(winner[valid]):
        photo = read_rgb(views["files"][i])
        mx, my, mass = maps[i]
        mx, my = vggt_original_xy(mx, my, *photo.size, views["in_hw"], (ih, iw))
        mx, my = (cv2.resize(m, size, interpolation=cv2.INTER_LINEAR) for m in (mx, my))
        tex = cv2.remap(np.asarray(photo), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # Feather only seams. Large-area averaging would blur grains and
        # double moving reflections across the wet part of the channel.
        weight = cv2.GaussianBlur((winner == i).astype('f'), (0, 0), 2.5) * (mass > .03)
        weight = cv2.resize(weight, size)
        atlas += tex * weight[:, :, None]
        total += weight
    atlas = (atlas / np.maximum(total, 1e-8)[:, :, None]).clip(0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(atlas).save(buf, "JPEG", quality=93, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_surface(views, points, keep=None, *, bounds=None, resolution=288):
    """Make a textured grid in viewer coordinates. The original point order
    must match views['valid'], optionally followed by a calibrated crop (keep).
    Returns None if the cloud lacks a dominant surface or sufficient coverage.
    """
    index = np.flatnonzero(views["valid"])
    if keep is not None:
        index = index[keep]
    if len(index) != len(points):
        raise ValueError("point map and displayed cloud do not correspond")
    if len(index) < 100:
        return None
    conf = views["conf"].ravel()[index]
    good = np.isfinite(points).all(axis=1) & np.isfinite(conf)
    if good.sum() < 100:
        return None
    good &= conf >= np.percentile(conf[good], 10)
    p, index, conf = points[good], index[good], conf[good]
    if bounds is None:
        frame = _terrain_frame(p)
        if frame is None:
            return None
        center, axes = frame
        p = (p - center) @ axes
        low, high = np.percentile(p[:, :2], [1, 99], axis=0)
    else:
        center, axes = np.zeros(3), np.eye(3)
        low, high = np.array(bounds).reshape(2, 2).T
    span = high - low
    if min(span) < 1e-7 or max(span) / min(span) > 10:
        return None
    pitch = max(span) / (resolution - 1)
    w, h = np.rint(span / pitch).astype(int) + 1
    x, y = ((p[:, :2] - low) / pitch).T
    inside = (x >= 0) & (x <= w-1) & (y >= 0) & (y <= h-1)
    if inside.sum() < 100:
        return None
    x, y, z = x[inside], y[inside], p[inside, 2] / pitch
    heights, valid = _grid_heights(x, y, z, (h, w))
    valid = _connected_surface(heights, valid, dominant_only=bounds is not None)
    if valid.mean() < .25:
        return None
    _, ih, iw = views["valid"].shape
    view_id, pixel = np.divmod(index[inside], ih * iw)
    atlas = _atlas(views, view_id, pixel, x, y, z, conf[inside], heights, valid)
    if valid.mean() < .25:
        return None
    # Zero means missing. Grid coordinates and connectivity are reconstructed
    # in WebGL, avoiding a large serialized vertex/index buffer.
    lo, hi = map(float, (heights[valid].min(), heights[valid].max()))
    step = max((hi - lo) / 65534, 1e-6)
    codes = np.where(valid, 1 + np.rint((heights - lo) / step), 0).astype("<u2")
    origin = center + axes @ np.r_[low, lo * pitch]
    return {"width": int(w), "height": int(h), "origin": origin.tolist(),
            "basis": (axes.T * pitch).tolist(), "step": step, "texture": atlas,
            "heightB64": base64.b64encode(codes.tobytes()).decode("ascii")}

