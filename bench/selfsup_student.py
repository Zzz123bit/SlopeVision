# -*- coding: utf-8 -*-
"""Student model trained from geometric pseudo-labels, scored against hidden truth.

Question: if the geometric pipeline is the only label source, how good a change-segmentation student can
it train, and where does it break?

Design rules, both taken from the teacher-noise analysis in docs/自监督标注框架.md:

  1. The label threshold has to sit at roughly 3 sigma of the teacher. A teacher noisier than that cannot
     label a 3 mm change at all, because the change is inside the noise. So a configuration labels changes
     above max(3 mm, 3 sigma) and the gold mask uses the same threshold; the numbers then say how small a
     change self-labelling can see with that backend's measured noise.
  2. Gating keeps three kinds of cells: clearly changed, clearly unchanged, and an uncertain band that is
     discarded. Dropping the negatives too would leave a degenerate dataset.

Three references put the pseudo-label numbers in context:
  * supervised ceiling - same student trained on truth labels (what any label source could reach);
  * appearance-only bound - |epoch1 - epoch0| with a truth-tuned threshold (what the images alone allow);
  * the teacher's own IoU on the cells it labelled.

Everything is averaged over three seeds with cuDNN in deterministic mode; single runs of this small model
swing by +-0.1 IoU, which is enough to invent or erase a conclusion.

Run:  python bench/selfsup_student.py
Out:  bench/runs/selfsup_student/{metrics.json,report.md,fig_student.png}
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
import torch.nn as nn
import torch.nn.functional as F

OUT = os.path.join(ROOT, "bench", "runs", "selfsup_student")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
N = 500
ORTHO = 384
ROI = (0.18, 0.82)
IGNORE = 255
TILE, STRIDE = 64, 48
SIGMAS = (1.0, 3.15)                 # near-perfect teacher / COLMAP+SGBM measured depth RMSE (mm)
SEEDS = (0, 1, 2)
STEPS = 400
TARGET = 3.0                         # the product's own change threshold, mm


# ------------------------------------------------------------------ scene + orthophoto
def _noise(cell, seed, size):
    r = np.random.default_rng(seed).normal(size=(max(size // cell + 2, 4),) * 2).astype(np.float32)
    r = cv2.resize(r, (size, size), interpolation=cv2.INTER_CUBIC)
    return r / (np.abs(r).max() + 1e-6)


def make_scene(seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32) / N + 0.5 / N
    soil = ((xx > .2) & (xx < .8) & (yy > .2) & (yy < .8)).astype(np.float32)
    h0 = soil * (0.0008 * _noise(10, seed, N) + 0.0004 * _noise(3, seed + 1, N))
    t = np.linspace(0, 1, 300)
    x0 = 0.30 + rng.uniform(-0.06, 0.10)
    amp = rng.uniform(0.02, 0.06)
    line = np.stack([(x0 + amp * np.sin(2 * np.pi * rng.uniform(0.8, 1.6) * t)) * N,
                     (0.28 + 0.40 * t) * N], 1).astype(np.int32)
    mask = np.full((N, N), 255, np.uint8)
    cv2.polylines(mask, [line], False, 0, 1)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5) / N
    depth = rng.uniform(0.008, 0.016)
    gully = depth * np.exp(-(dist / rng.uniform(0.012, 0.020)) ** 2) * np.clip((yy - .28) / .05, 0, 1) \
        * np.clip((.68 - yy) / .05, 0, 1)
    cx, cy = rng.uniform(0.45, 0.72), rng.uniform(0.38, 0.62)
    cdep = rng.uniform(0.012, 0.022)
    collapse = cdep * np.clip(1 - (np.hypot(xx - cx, yy - cy) / rng.uniform(0.02, 0.045)) ** 2, 0, None)
    mx, my = rng.uniform(0.30, 0.62), rng.uniform(0.62, 0.78)
    mound = rng.uniform(0.003, 0.008) * np.clip(1 - (np.hypot(xx - mx, yy - my) / 0.05) ** 2, 0, None)
    h1 = h0 - gully - collapse + mound
    tex_seed = int(rng.integers(0, 10_000))
    mod = (1 + 0.22 * _noise(20, tex_seed, N) + 0.18 * _noise(6, tex_seed + 1, N)
           + 0.12 * _noise(2, tex_seed + 2, N))
    base = np.array([105, 80, 58], np.float32) * rng.uniform(0.82, 1.18)
    tex = np.clip(base[None, None] * mod[..., None], 0, 255)
    border = np.ones((N, N), bool)
    border[int(.2 * N):int(.8 * N), int(.2 * N):int(.8 * N)] = False
    tex[border] = np.clip(np.array([175, 170, 160], np.float32) * mod[border][:, None], 0, 255)
    return h0.astype(np.float32), h1.astype(np.float32), tex.astype(np.uint8)


def shaded(tex, h, h0):
    gy, gx = np.gradient(h, 1.0 / N)
    nrm = np.stack([-gx, -gy, np.ones_like(h)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    light = np.array([.45, .30, .84], np.float32)
    light /= np.linalg.norm(light)
    s = (0.65 + 0.35 * np.clip(nrm @ light, 0, 1)) / (0.65 + 0.35 * light[2])
    s = s * (1 - 6 * np.clip(h0 - h, 0, 0.02))
    return np.clip(tex.astype(np.float32) * s[..., None], 0, 255)


def ortho_pair(h0, h1, tex, side=ORTHO):
    lo, hi = ROI
    idx = np.clip((np.linspace(lo, hi, side) * N).astype(int), 0, N - 1)
    i0 = shaded(tex, h0, h0)[np.ix_(idx, idx)]
    i1 = shaded(tex, h1, h0)[np.ix_(idx, idx)]
    return i0.astype(np.uint8), i1.astype(np.uint8), h0[np.ix_(idx, idx)], h1[np.ix_(idx, idx)]


# ------------------------------------------------------------------ labels
def teacher_labels(g0, g1, sigma_mm, thr_mm, margin_mm, rng):
    """Pseudo-labels from a noisy teacher. margin_mm=None hard-thresholds, otherwise the band is ignored."""
    noisy = g1 + rng.normal(0, sigma_mm / 1000.0, g1.shape).astype(np.float32)
    d = noisy - g0
    d = d - np.median(d)                                   # stable-zone global offset removal
    t = thr_mm / 1000.0
    if margin_mm is None:
        lab = np.zeros(d.shape, np.int64)
        lab[d < -t] = 1
        lab[d > t] = 2
        return lab
    m = margin_mm / 1000.0
    lab = np.full(d.shape, IGNORE, np.int64)
    lab[d < -(t + m)] = 1
    lab[d > (t + m)] = 2
    lab[np.abs(d) <= max(t - m, 0.0)] = 0
    return lab


def truth_labels(g0, g1, thr_mm):
    d = g1 - g0
    lab = np.zeros(d.shape, np.int64)
    lab[d < -thr_mm / 1000.0] = 1
    lab[d > thr_mm / 1000.0] = 2
    return lab


def iou(pred, gold, cls):
    p, g = pred == cls, gold == cls
    return np.count_nonzero(p & g) / max(np.count_nonzero(p | g), 1)


def change_iou(pred, gold):
    p, g = pred > 0, gold > 0
    return np.count_nonzero(p & g) / max(np.count_nonzero(p | g), 1)


# ------------------------------------------------------------------ student
class Student(nn.Module):
    def __init__(self, cin=6, n=32):
        super().__init__()

        def blk(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, 1, 1), nn.BatchNorm2d(b), nn.ReLU(True),
                                 nn.Conv2d(b, b, 3, 1, 1), nn.BatchNorm2d(b), nn.ReLU(True))
        self.e1, self.e2, self.e3 = blk(cin, n), blk(n, n * 2), blk(n * 2, n * 4)
        self.d2, self.d1 = blk(n * 4 + n * 2, n * 2), blk(n * 2 + n, n)
        self.head = nn.Conv2d(n, 3, 1)

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        b2 = self.d2(torch.cat([F.interpolate(c, scale_factor=2, mode="bilinear", align_corners=False), b], 1))
        return self.head(self.d1(torch.cat([F.interpolate(b2, scale_factor=2, mode="bilinear",
                                                         align_corners=False), a], 1)))


def tile_origins(side, tile=TILE, stride=STRIDE):
    out = list(range(0, side - tile + 1, stride))
    if out[-1] != side - tile:
        out.append(side - tile)
    return [(a, b) for a in out for b in out]


def stack_tiles(scenes, labeller):
    xs, ys = [], []
    for h0, h1, tex in scenes:
        i0, i1, g0, g1 = ortho_pair(h0, h1, tex)
        lab = labeller(g0, g1)
        pair = np.concatenate([i0, i1], -1).astype(np.float32) / 255.0
        for (a, b) in tile_origins(ORTHO):
            xs.append(pair[a:a + TILE, b:b + TILE].transpose(2, 0, 1))
            ys.append(lab[a:a + TILE, b:b + TILE])
    return torch.tensor(np.stack(xs), dtype=torch.float32), torch.tensor(np.stack(ys), dtype=torch.long)


def _fit(xs, ys, seed, steps=STEPS):
    torch.manual_seed(seed)
    np.random.seed(seed)
    pos = torch.tensor([i for i in range(len(ys)) if (ys[i] == 1).float().mean() > 0.02])
    model = Student().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    weight = torch.tensor([1.0, 4.0, 6.0], device=DEV)
    losses = []
    for step in range(steps):
        if step % 2 == 0 and len(pos):
            idx = torch.cat([pos[torch.randint(0, len(pos), (16,))], torch.randint(0, len(ys), (16,))])
        else:
            idx = torch.randint(0, len(ys), (32,))
        xb, yb = xs[idx].to(DEV), ys[idx].to(DEV)
        loss = F.cross_entropy(model(xb), yb, weight=weight, ignore_index=IGNORE)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return model, {"label_coverage": float((ys != IGNORE).float().mean()),
                   "positive_tiles": int(len(pos)),
                   "loss_start": float(np.mean(losses[:20])), "loss_end": float(np.mean(losses[-20:]))}


@torch.no_grad()
def predict_scene(model, entry):
    h0, h1, tex = entry
    i0, i1, g0, g1 = ortho_pair(h0, h1, tex)
    pair = torch.tensor(np.concatenate([i0, i1], -1).astype(np.float32) / 255.0, device=DEV).permute(2, 0, 1)
    out = torch.full((3, ORTHO, ORTHO), -1e4)
    for (a, b) in tile_origins(ORTHO):
        out[:, a:a + TILE, b:b + TILE] = F.log_softmax(
            model(pair[:, a:a + TILE, b:b + TILE].unsqueeze(0)), 1)[0]
    return out.argmax(0).cpu().numpy()


def score(model, test_scenes, thr_mm, sigma_mm=None, margin_mm=None):
    vals, teach_vals = [], []
    for k, sc in enumerate(test_scenes):
        pred = predict_scene(model, sc)
        h0, h1, tex = sc
        _, _, g0, g1 = ortho_pair(h0, h1, tex)
        gold = truth_labels(g0, g1, thr_mm)
        vals.append(change_iou(pred, gold))
        if sigma_mm is not None:
            teach = teacher_labels(g0, g1, sigma_mm, thr_mm, margin_mm, np.random.default_rng(100 + k))
            seen = teach != IGNORE
            teach_vals.append(change_iou(np.where(seen, teach, 0), gold))
    return float(np.mean(vals)), (float(np.mean(teach_vals)) if teach_vals else None)


def image_diff_reference(test_scenes, thr_mm):
    """Appearance-only bound: |i1-i0| thresholded at the percentile truth would have picked."""
    vals = []
    for sc in test_scenes:
        h0, h1, tex = sc
        i0, i1, g0, g1 = ortho_pair(h0, h1, tex)
        gold = truth_labels(g0, g1, thr_mm) > 0
        field = np.abs(i0.astype(np.float32) - i1.astype(np.float32)).mean(-1)
        best = 0.0
        for q in (80, 85, 90, 93, 95, 97, 98, 99):
            pred = field > np.percentile(field, q)
            tp = np.count_nonzero(pred & gold)
            best = max(best, tp / max(np.count_nonzero(pred | gold), 1))
        vals.append(float(best))
    return float(np.mean(vals))


def main():
    os.makedirs(OUT, exist_ok=True)
    t_all = time.time()
    print("[1/3] scenes", flush=True)
    scenes = [make_scene(200 + k) for k in range(10)]
    train_scenes, test_scenes = scenes[:7], scenes[7:]
    print("      train 7 / test 3 scenes", flush=True)

    configs = [
        {"name": "supervised ceiling @3mm", "kind": "sup", "thr": TARGET},
        {"name": "supervised ceiling @9.45mm", "kind": "sup", "thr": 9.45},
        {"name": "pseudo hard s=1", "kind": "pseudo", "sigma": 1.0, "thr": TARGET, "margin": None},
        {"name": "pseudo gated s=1", "kind": "pseudo", "sigma": 1.0, "thr": TARGET, "margin": 1.0},
        {"name": "pseudo hard s=3.15", "kind": "pseudo", "sigma": 3.15, "thr": 9.45, "margin": None},
        {"name": "pseudo gated s=3.15", "kind": "pseudo", "sigma": 3.15, "thr": 9.45, "margin": 3.15},
    ]
    results, keep = [], {}
    print("[2/3] training (3 seeds per config)", flush=True)
    for cfg in configs:
        ious, teachs, covs = [], [], []
        for seed in SEEDS:
            if cfg["kind"] == "sup":
                xs, ys = stack_tiles(train_scenes, lambda a, b: truth_labels(a, b, cfg["thr"]))
            else:
                rng = np.random.default_rng(seed)
                xs, ys = stack_tiles(train_scenes, lambda a, b: teacher_labels(
                    a, b, cfg["sigma"], cfg["thr"], cfg["margin"], rng))
            model, tr = _fit(xs, ys, seed)
            val, teach = score(model, test_scenes, cfg["thr"], cfg.get("sigma"), cfg.get("margin"))
            ious.append(val)
            teachs.append(teach or float("nan"))
            covs.append(tr["label_coverage"])
            if seed == 0:
                keep[cfg["name"]] = (model, tr)
        rec = {"config": cfg["name"], "thr_mm": cfg["thr"], "sigma_mm": cfg.get("sigma"),
               "margin_mm": cfg.get("margin"), "seeds": list(SEEDS),
               "label_coverage": float(np.mean(covs)),
               "student_iou_mean": float(np.mean(ious)), "student_iou_std": float(np.std(ious)),
               "student_iou_runs": [round(v, 3) for v in ious],
               "teacher_iou_mean": (None if np.isnan(np.mean(teachs)) else float(np.nanmean(teachs))),
               "image_diff_bound": image_diff_reference(test_scenes, cfg["thr"])}
        results.append(rec)
        print(f"      {cfg['name']:>26}  IoU {rec['student_iou_mean']:.3f} +- {rec['student_iou_std']:.3f}  "
              f"teacher {rec['teacher_iou_mean']}  bound {rec['image_diff_bound']:.3f}", flush=True)

    metrics = {"scenes": 10, "train": 7, "test": 3, "side": ORTHO, "tile": TILE, "stride": STRIDE,
               "steps": STEPS, "target_mm": TARGET, "device": DEV, "results": results,
               "seconds_total": round(time.time() - t_all, 1)}
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("[3/3] figure", flush=True)
    model = keep["pseudo gated s=3.15"][0]
    sc = test_scenes[0]
    pred = predict_scene(model, sc)
    i0, i1, g0, g1 = ortho_pair(*sc)
    gold = truth_labels(g0, g1, 9.45)
    teach = teacher_labels(g0, g1, 3.15, 9.45, 3.15, np.random.default_rng(0))

    def colour(lab):
        c = np.zeros(lab.shape + (3,), np.uint8)
        c[lab == 1] = (214, 60, 60)
        c[lab == 2] = (60, 110, 214)
        c[lab == IGNORE] = (215, 215, 215)
        return c
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 5, figsize=(19, 4.3))
    ax[0].imshow(i0); ax[0].set_title("epoch 0 orthophoto")
    ax[1].imshow(i1); ax[1].set_title("epoch 1 orthophoto")
    ax[2].imshow(colour(gold)); ax[2].set_title("truth (>= 9.45 mm)")
    ax[3].imshow(colour(teach)); ax[3].set_title("teacher label, gated (s=3.15 mm)")
    ax[4].imshow(colour(pred)); ax[4].set_title("student prediction")
    for a in ax:
        a.axis("off")
    fig.suptitle("Trained only on geometric pseudo-labels - red erosion, blue deposition, grey ignored",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_student.png"), dpi=120)

    with open(os.path.join(OUT, "report.md"), "w", encoding="utf-8") as f:
        f.write("# Student model trained from geometric pseudo-labels\n\n")
        f.write("Threshold = max(3 mm, 3 sigma_teacher); gold uses the same threshold; 3 seeds per config.\n\n")
        f.write("| config | thr (mm) | label coverage | student IoU (mean +- std) | teacher IoU | "
                "appearance bound |\n| --- | --- | --- | --- | --- | --- |\n")
        for r in results:
            tv = "-" if r["teacher_iou_mean"] is None else f"{r['teacher_iou_mean']:.3f}"
            f.write(f"| {r['config']} | {r['thr_mm']:.2f} | {r['label_coverage']:.2f} | "
                    f"{r['student_iou_mean']:.3f} +- {r['student_iou_std']:.3f} | {tv} | "
                    f"{r['image_diff_bound']:.3f} |\n")
    print("saved", OUT)
    return metrics


if __name__ == "__main__":
    m = main()
    print(json.dumps(m["results"], ensure_ascii=False, indent=1))
