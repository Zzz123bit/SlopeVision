"""Self-supervision from geometry: multi-view correspondences as free labels.

The project has no annotated soil-box dataset, but it does have something almost as useful: known camera
geometry. Once a frame has poses and depths, the same 3D surface point can be projected into two views, and
the two image patches around it describe the same material. That correspondence is a label, and it costs
nothing to produce.

This module turns that into a contrastive-training pipeline:

    points + poses + depths  ->  visible-in-both pairs  ->  patch positives  ->  InfoNCE encoder
                                                                                    |
                                        retrieval recall / matching quality  <------+

It also carries the region-level half of the framework: a geometric teacher (DoD) produces change labels
with a confidence gate, and `label_scores` measures what those auto-labels would score against a hidden
gold mask. Those two pieces are what a student model would be trained on.

Torch is imported lazily so the rest of the package keeps working on machines that only run the CPU paths.
"""
import numpy as np

_UNSET = object()


def _torch():
    import torch
    return torch


def camera_from_lookat(eye, target=(0.5, 0.5, 0.0), up=(0.0, 0.0, 1.0), focal=900.0, width=1008, height=756,
                       roll_axis=_UNSET):
    """World->camera matrix and intrinsics for a camera at `eye` looking at `target`.

    Mirrors the convention used by twoep_scene: the image x axis is `cross(z, up)`, y is `cross(z, x)`.
    Returns (R, t, K) with p_cam = R @ p_world + t and uv = K @ p_cam / z.
    """
    eye = np.asarray(eye, np.float64)
    z = np.asarray(target, np.float64) - eye
    z /= np.linalg.norm(z)
    up = np.asarray(up, np.float64)
    if roll_axis is _UNSET:
        x = np.cross(z, up)
    else:
        x = np.asarray(roll_axis, np.float64)
    x = x - z * (x @ z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    t = -R @ eye
    K = np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])
    return R, t, K


def project(points_world, R, t, K):
    """World points (N,3) -> pixel coords (N,2), camera depth (N,) and in-frame mask."""
    pc = np.asarray(points_world, np.float64) @ np.asarray(R).T + np.asarray(t)
    z = pc[:, 2]
    front = z > 1e-6
    uv = np.zeros((len(pc), 2), np.float64)
    safe = np.where(front, z, 1.0)
    uv[:, 0] = K[0, 0] * pc[:, 0] / safe + K[0, 2]
    uv[:, 1] = K[1, 1] * pc[:, 1] / safe + K[1, 2]
    W, H = 2 * K[0, 2], 2 * K[1, 2]
    inside = front & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    return uv, z, inside


def visible_pairs(points, cam_a, cam_b, depth_a, depth_b, tol=0.004):
    """Points seen by both cameras without occlusion.

    A point is visible in a view when its projected depth matches that view's depth buffer; a wall or rim
    in front of the surface breaks the match, which is exactly the occlusion test we want.
    """
    uv_a, z_a, in_a = project(points, *cam_a)
    uv_b, z_b, in_b = project(points, *cam_b)
    H, W = depth_a.shape
    ia = np.clip(uv_a[:, 1].astype(int), 0, H - 1)
    ja = np.clip(uv_a[:, 0].astype(int), 0, W - 1)
    ib = np.clip(uv_b[:, 1].astype(int), 0, H - 1)
    jb = np.clip(uv_b[:, 0].astype(int), 0, W - 1)
    ok = in_a & in_b & (np.abs(depth_a[ia, ja] - z_a) < tol) & (np.abs(depth_b[ib, jb] - z_b) < tol)
    return uv_a, uv_b, ok


def dov_labels(h0, h1, thr=0.003):
    """Region labels from a difference-of-surfaces pair: -1 erosion, +1 deposition, 0 no change."""
    d = np.asarray(h1, np.float64) - np.asarray(h0, np.float64)
    lab = np.zeros(d.shape, np.int8)
    lab[d < -thr] = -1
    lab[d > thr] = 1
    return lab, d


def label_scores(pred, gold):
    """Precision / recall / IoU of auto-labels against a hidden gold mask, per class."""
    pred = np.asarray(pred).ravel()
    gold = np.asarray(gold).ravel()
    out = {}
    for name, p, g in (("erosion", pred == -1, gold == -1), ("deposition", pred == 1, gold == 1),
                       ("any_change", pred != 0, gold != 0)):
        tp = np.count_nonzero(p & g)
        fp = np.count_nonzero(p & ~g)
        fn = np.count_nonzero(~p & g)
        out[name] = {
            "precision": float(tp / max(tp + fp, 1)),
            "recall": float(tp / max(tp + fn, 1)),
            "iou": float(tp / max(tp + fp + fn, 1)),
            "pred_frac": float(np.count_nonzero(p) / p.size),
            "gold_frac": float(np.count_nonzero(g) / g.size),
            "tp": int(tp), "fp": int(fp), "fn": int(fn),
        }
    return out


# --------------------------------------------------------------------------- torch side
def crop_patches(image, uv, size):
    """Crop square patches at integer pixel centres.

    image (C,H,W) tensor, uv (N,2) pixel coordinates -> (N,C,size,size). Crops are rounded to whole pixels and
    clamped at the border; at 64 px the half-pixel rounding costs nothing next to the appearance shift we
    are trying to be invariant to.
    """
    torch = _torch()
    C, H, W = image.shape
    half = size // 2
    cx = uv[:, 0].round().long().clamp(0, W - 1)
    cy = uv[:, 1].round().long().clamp(0, H - 1)
    off_y = torch.arange(-half, size - half, device=image.device)
    off_x = torch.arange(-half, size - half, device=image.device)
    ys = (cy[:, None, None] + off_y[None, :, None]).expand(-1, size, size).clamp(0, H - 1)
    xs = (cx[:, None, None] + off_x[None, None, :]).expand(-1, size, size).clamp(0, W - 1)
    out = image[:, ys, xs]
    return out.permute(1, 0, 2, 3).contiguous()


def make_encoder(width=32, dim=128):
    """Small conv encoder; trained from scratch, so the demo does not need pretrained weights."""
    torch = _torch()
    import torch.nn as nn

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            def block(cin, cout, stride):
                return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.BatchNorm2d(cout), nn.ReLU(True))
            self.body = nn.Sequential(
                block(3, width, 2), block(width, width * 2, 2), block(width * 2, width * 2, 2),
                block(width * 2, width * 4, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.head = nn.Linear(width * 4, dim)

        def forward(self, x):
            z = self.head(self.body(x))
            return nn.functional.normalize(z, dim=-1)

    return Encoder()


def augment(patches, strength=0.25):
    """Brightness/contrast/gamma jitter plus blur and noise - the appearance shift a re-visit really has."""
    torch = _torch()
    n = patches.shape[0]
    dev = patches.device
    scale = 1 + (torch.rand(n, 1, 1, 1, device=dev) * 2 - 1) * strength
    bias = (torch.rand(n, 1, 1, 1, device=dev) * 2 - 1) * strength * 0.4
    out = (patches * scale + bias).clamp(0, 1)
    out = out ** (1 + (torch.rand(n, 1, 1, 1, device=dev) * 2 - 1) * strength * 0.6)
    if torch.rand(1).item() < 0.5:
        out = torch.nn.functional.avg_pool2d(out, 3, 1, 1)
    out = (out + torch.randn_like(out) * 0.02).clamp(0, 1)
    return out


def info_nce(z1, z2, tau=0.07):
    torch = _torch()
    import torch.nn.functional as F
    logits = z1 @ z2.t() / tau
    target = torch.arange(z1.shape[0], device=z1.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))
