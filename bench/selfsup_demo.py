# -*- coding: utf-8 -*-
"""Self-supervised labelling demo: can geometry supply the labels, and does contrastive training help?

Run:  python bench/selfsup_demo.py
Out:  bench/runs/selfsup/{metrics.json,report.md,fig_selfsup.png}
      workspace/selfsup/scene/  (rendered views + depth, regenerated each run)

What it measures
  1. retrieval   - given a patch in view A, is the true patch in view B recovered?
                   raw pixels vs a contrastively trained encoder, clean and under appearance jitter.
  2. auto-labels - the geometric teacher (difference of surfaces) is corrupted with noise of increasing
                   sigma; precision / recall / IoU against the hidden truth show how far a self-labelled
                   change mask can be trusted.

The scene is twoep_scene's synthetic soil board: 1 m x 1 m, 1 mm heightfield, known camera ring, known
change. Nothing is trained on labelled data at any point - the labels come from projection geometry.
"""
import json
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import twoep_scene as S
from slopevision import selfsup

OUT = os.path.join(ROOT, "bench", "runs", "selfsup")
SCENE = os.path.join(ROOT, "workspace", "selfsup", "scene")
PATCH = 64
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- rendering with depth
def render_rgbd(color, hfield, cam_pos, dev="cuda"):
    """twoep_scene.render + camera-space depth (metres along the optical axis)."""
    c = torch.tensor(cam_pos, dtype=torch.float32, device=dev)
    z = torch.tensor([0.5, 0.5, 0.0], device=dev) - c
    z = z / z.norm()
    x = torch.linalg.cross(z, torch.tensor([0., 0., 1.], device=dev))
    x = x / x.norm()
    y = torch.linalg.cross(z, x)
    v, u = torch.meshgrid(torch.arange(S.H, device=dev) + .5, torch.arange(S.W, device=dev) + .5, indexing="ij")
    d = ((u - S.W / 2) / S.FOC)[..., None] * x + ((v - S.H / 2) / S.FOC)[..., None] * y + z
    d = d / d.norm(dim=-1, keepdim=True)
    t = torch.zeros(S.H, S.W, device=dev)
    hit = torch.zeros(S.H, S.W, dtype=torch.bool, device=dev)
    for _ in range(4000):
        t = torch.where(hit, t, t + S.STEP)
        p = c + d * t[..., None]
        hh = S.samp(hfield, p[..., 0].flatten(), p[..., 1].flatten()).view(S.H, S.W)
        inside = ((p[..., 0] >= 0) & (p[..., 0] <= 1) & (p[..., 1] >= 0) & (p[..., 1] <= 1))
        hit = hit | (inside & (p[..., 2] <= hh)) | (p[..., 2] < -0.02)
        if bool(hit.all()):
            break
    p = c + d * t[..., None]
    img = S.samp(color[None], p[..., 0].flatten(), p[..., 1].flatten()).view(3, S.H, S.W)
    inside = ((p[..., 0] >= 0) & (p[..., 0] <= 1) & (p[..., 1] >= 0) & (p[..., 1] <= 1)).float()
    rgb = (img * inside + 90 * (1 - inside)).permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy()
    zcam = ((p - c) @ z).cpu().numpy().astype(np.float32)
    return rgb, zcam


def render_scene(poses, h, tex, h0):
    col = torch.tensor(S.shaded(tex, h, h0), device=DEV).permute(2, 0, 1)
    hf = torch.tensor(h, device=DEV)[None, None]
    out = []
    for pos in poses:
        rgb, depth = render_rgbd(col, hf, pos, DEV)
        out.append((rgb, depth, np.asarray(pos, np.float64)))
    return out


def to_tensor(rgb):
    return torch.tensor(rgb.astype(np.float32) / 255.0, device=DEV).permute(2, 0, 1).contiguous()


def standardize(p):
    m = p.mean(dim=(1, 2, 3), keepdim=True)
    s = p.std(dim=(1, 2, 3), keepdim=True) + 1e-6
    return (p - m) / s


def surface_points(h, n=4000, rng=None):
    """Sample 3D points on the soil area of a heightfield."""
    rng = rng or np.random.default_rng(0)
    uv = rng.random((n, 2)) * 0.56 + 0.22
    ij = np.clip((uv * S.N).astype(int), 0, S.N - 1)
    return np.stack([uv[:, 0], uv[:, 1], h[ij[:, 0], ij[:, 1]]], 1)


def main():
    t_all = time.time()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(SCENE, exist_ok=True)
    metrics = {"device": DEV, "patch": PATCH}

    print("[1/5] rendering two epochs + held-out views", flush=True)
    h0, h1 = S.heightfields()
    tex = S.texture()
    train_poses = S.cam_ring(6, S.CAM_DIST + 0.05, 45, 2, S.JITTER)
    eval_poses = S.cam_ring(4, S.CAM_DIST + 0.09, 45, 7, S.JITTER)
    t0 = time.time()
    scenes = {"train": render_scene(train_poses, h1, tex, h0), "eval": render_scene(eval_poses, h1, tex, h0)}
    print(f"      {len(train_poses) + len(eval_poses)} views in {time.time() - t0:.0f}s", flush=True)

    cams = {}
    for split, views in scenes.items():
        for i, (rgb, depth, pos) in enumerate(views):
            cams[(split, i)] = selfsup.camera_from_lookat(pos, focal=S.FOC, width=S.W, height=S.H)
            cv2.imwrite(os.path.join(SCENE, f"{split}{i}_rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    # ------------------------------------------------------------------ 2. geometry gives positive pairs
    print("[2/5] building correspondences from known poses", flush=True)
    rng = np.random.default_rng(1)
    pts = surface_points(h1, 6000, rng)
    train_pairs = []
    for a in range(len(train_poses)):
        for b in range(a + 1, len(train_poses)):
            uva, uvb, ok = selfsup.visible_pairs(
                pts, cams[("train", a)], cams[("train", b)],
                scenes["train"][a][1], scenes["train"][b][1], tol=0.004)
            idx = np.flatnonzero(ok)
            if len(idx) > 48:
                train_pairs.append((a, b, uva[idx], uvb[idx]))
    n_pairs = sum(len(p[2]) for p in train_pairs)
    print(f"      {len(train_pairs)} view pairs, {n_pairs} candidate positive pairs", flush=True)

    # ------------------------------------------------------------------ 3. contrastive training
    print("[3/5] training patch encoder (no labels used)", flush=True)
    torch.manual_seed(0)
    enc = selfsup.make_encoder().to(DEV)
    opt = torch.optim.AdamW(enc.parameters(), lr=1.5e-3, weight_decay=1e-4)
    imgs = [to_tensor(v[0]) for v in scenes["train"]]
    steps, batch = 400, 96
    losses = []
    t0 = time.time()
    for step in range(steps):
        pi = train_pairs[rng.integers(len(train_pairs))]
        a, b, uva, uvb = pi
        sel = rng.choice(len(uva), size=min(batch, len(uva)), replace=False)
        pa = selfsup.crop_patches(imgs[a], torch.tensor(uva[sel], device=DEV), PATCH)
        pb = selfsup.crop_patches(imgs[b], torch.tensor(uvb[sel], device=DEV), PATCH)
        za = enc(standardize(pa))
        zb = enc(standardize(pb))
        loss = selfsup.info_nce(za, zb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 100 == 0:
            print(f"      step {step + 1}/{steps}  loss {np.mean(losses[-100:]):.3f}", flush=True)
    metrics["train"] = {"steps": steps, "batch": batch, "pairs": n_pairs,
                        "loss_start": float(np.mean(losses[:20])), "loss_end": float(np.mean(losses[-20:])),
                        "seconds": round(time.time() - t0, 1)}
    enc.eval()

    # ------------------------------------------------------------------ 4. retrieval: does it match?
    print("[4/5] retrieval on held-out views", flush=True)
    (ra, da, _), (rb, db, _) = scenes["eval"][0], scenes["eval"][1]
    ia = torch.tensor(ra.astype(np.float32) / 255.0, device=DEV).permute(2, 0, 1)
    ib = torch.tensor(rb.astype(np.float32) / 255.0, device=DEV).permute(2, 0, 1)
    uva, uvb, ok = selfsup.visible_pairs(pts, cams[("eval", 0)], cams[("eval", 1)], da, db, tol=0.004)
    idx = np.flatnonzero(ok)[:300]
    qa = torch.tensor(uva[idx], device=DEV)
    qb = torch.tensor(uvb[idx], device=DEV)

    def view_shift(img, rng, strength=0.30):
        """One global exposure/white-balance/blur change for a whole visit - the shift a re-visit really has."""
        scale = 1 + rng.uniform(-strength, strength)
        bias = rng.uniform(-0.10, 0.10)
        gamma = float(np.exp(rng.uniform(-0.45, 0.45)))
        out = ((img * scale + bias).clamp(0, 1)) ** gamma
        if rng.random() < 0.5:
            out = F.avg_pool2d(out.unsqueeze(0), 3, 1, 1)[0]
        out = (out + torch.randn_like(out) * 0.012).clamp(0, 1)
        return out

    def descriptors(kind, patches):
        if kind == "raw":
            small = F.avg_pool2d(patches, 4)
            return F.normalize(standardize(small).flatten(1), dim=-1)
        with torch.no_grad():
            return enc(standardize(patches))

    def match_stats(feat_a, feat_b):
        sim = feat_a @ feat_b.t()
        diag = sim.diag()[:, None]
        rank = (sim > diag).sum(1)
        return {"recall1": float((rank == 0).float().mean()),
                "recall5": float((rank < 5).float().mean()),
                "median_rank": int(rank.median()),
                "n": int(len(rank))}

    rng_v = np.random.default_rng(11)
    ia_shift = view_shift(ia, rng_v)
    ib_shift = view_shift(ib, rng_v)
    results = {}
    for kind in ("raw", "ssl"):
        results[kind] = {
            "clean": match_stats(descriptors(kind, selfsup.crop_patches(ia, qa, PATCH)),
                                 descriptors(kind, selfsup.crop_patches(ib, qb, PATCH))),
            "visit_shift": match_stats(descriptors(kind, selfsup.crop_patches(ia_shift, qa, PATCH)),
                                       descriptors(kind, selfsup.crop_patches(ib_shift, qb, PATCH))),
        }
    metrics["retrieval"] = results
    print("      " + json.dumps(results, ensure_ascii=False))

    # classical reference: SIFT + ratio test on the same two views
    ga = cv2.cvtColor(ra, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(rb, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create()
    ka, desa = sift.detectAndCompute(ga, None)
    kb, desb = sift.detectAndCompute(gb, None)
    good = []
    if desa is not None and desb is not None and len(desa) > 2:
        bf = cv2.BFMatcher(cv2.NORM_L2)
        for m, n in bf.knnMatch(desa, desb, k=2):
            if m.distance < 0.75 * n.distance:
                good.append((ka[m.queryIdx].pt, kb[m.trainIdx].pt))
    sift_ok = 0
    sift_err = []
    for q, t in zip(uva[idx], uvb[idx]):
        if not good:
            break
        arr = np.array([g[0] for g in good])
        j = np.argmin(np.linalg.norm(arr - q, axis=1))
        if np.linalg.norm(arr[j] - q) <= 6.0:
            e = np.linalg.norm(np.array(good[j][1]) - t) * 1.28
            sift_err.append(e)
            sift_ok += int(e < 5.0)
    metrics["retrieval"]["sift"] = {"keypoints_a": len(ka), "keypoints_b": len(kb), "ratio_matches": len(good),
                                    "matched_queries": len(sift_err),
                                    "acc_5mm": float(sift_ok / max(len(sift_err), 1)),
                                    "median_err_mm": float(np.median(sift_err)) if sift_err else None}

    # ------------------------------------------------------------------ 5. how good are auto-labels?
    print("[5/5] auto-label quality vs teacher noise", flush=True)
    gold = np.abs(h1 - h0) > 0.003
    label_rows = []
    for sigma_mm in (0.0, 1.0, 2.0, 3.0, 5.0):
        noisy = h1 + rng.normal(0, sigma_mm / 1000.0, h1.shape).astype(np.float32)
        for thr_mm in (2.0, 3.0, 5.0):
            pred = np.abs(noisy - h0) > thr_mm / 1000.0
            tp = int(np.count_nonzero(pred & gold))
            fp = int(np.count_nonzero(pred & ~gold))
            fn = int(np.count_nonzero(~pred & gold))
            label_rows.append({"sigma_mm": sigma_mm, "thr_mm": thr_mm,
                               "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                               "iou": tp / max(tp + fp + fn, 1)})
    metrics["auto_labels"] = label_rows
    best = max(label_rows, key=lambda r: r["iou"])
    print(f"      best IoU {best['iou']:.3f} at sigma={best['sigma_mm']} mm thr={best['thr_mm']} mm")

    # confidence-gated labels: label only what is clearly changed or clearly unchanged, ignore the band
    gate_rows = []
    for sigma_mm in (0.0, 1.0, 2.0, 3.0, 5.0):
        noisy = h1 + rng.normal(0, sigma_mm / 1000.0, h1.shape).astype(np.float32)
        d = noisy - h0
        for margin_mm in (0.0, 1.0, 2.0, 3.0):
            t = 3.0 / 1000.0
            m = margin_mm / 1000.0
            pos = d < -(t + m)
            neg = np.abs(d) <= max(t - m, 0.0)
            labeled = pos | neg
            tp = int(np.count_nonzero(pos & gold))
            precision = tp / max(int(np.count_nonzero(pos)), 1)
            recall = tp / max(int(np.count_nonzero(gold)), 1)
            n_lab = int(np.count_nonzero(labeled))
            gate_rows.append({"sigma_mm": sigma_mm, "margin_mm": margin_mm,
                              "precision": precision, "recall": recall,
                              "coverage": n_lab / d.size,
                              "iou_on_labeled": tp / max(int(np.count_nonzero(pos | gold)), 1)})
    metrics["gated_labels"] = gate_rows
    g_best = max([r for r in gate_rows if r["coverage"] > 0.25], key=lambda r: r["precision"])
    print(f"      gated best precision {g_best['precision']:.2f} at sigma={g_best['sigma_mm']} "
          f"margin={g_best['margin_mm']} coverage={g_best['coverage']:.2f}")

    metrics["seconds_total"] = round(time.time() - t_all, 1)
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------ figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].imshow(ra)
    ax[0].set_title("view A (rendered, known pose)")
    ax[0].axis("off")
    k = 6
    pa_view = selfsup.crop_patches(ia, qa[:k], PATCH).permute(0, 2, 3, 1).cpu().numpy()
    pb_view = selfsup.crop_patches(ib, qb[:k], PATCH).permute(0, 2, 3, 1).cpu().numpy()
    tile = np.concatenate([np.concatenate([p for p in pa_view], 1),
                           np.concatenate([p for p in pb_view], 1)], 0)
    ax[1].imshow(np.clip(tile, 0, 1))
    ax[1].set_title("geometry-labelled positive pairs (top A / bottom B)")
    ax[1].axis("off")
    for thr in (2.0, 3.0, 5.0):
        rows = [r for r in label_rows if r["thr_mm"] == thr]
        ax[2].plot([r["sigma_mm"] for r in rows], [r["iou"] for r in rows], "o-", label=f"thr {thr:g} mm")
    ax[2].set_xlabel("teacher noise sigma (mm)")
    ax[2].set_ylabel("IoU of auto change mask")
    ax[2].set_title("auto-label quality vs geometric noise")
    ax[2].legend()
    ax[2].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_selfsup.png"), dpi=130)
    print("saved", os.path.join(OUT, "metrics.json"))
    return metrics


if __name__ == "__main__":
    m = main()
    print(json.dumps(m["retrieval"], ensure_ascii=False, indent=2))
