"""Pipeline self-test on synthetic data with known ground truth. Run: python test_synth.py"""
import argparse
import math
import tempfile
import time
from slopevision import pipeline, synth


def run_check(out_dir):
    stages = [0.0, 0.35, 0.7, 1.0]
    epochs = []
    for k, s in enumerate(stages):
        e = synth.make_epoch(s, seed=10 + k)
        e.update(name=f"T{k}", time_h=k * 0.5)
        epochs.append(e)
    cfg = {"markers": synth.marker_layout(), "cell": 0.005,
           "zones": [{"name": "bare (control)", "box": [0.0, 0.5, 0, 1], "control": True},
                     {"name": "mulch/mesh", "box": [0.5, 1.0, 0, 1], "control": False}]}
    t = time.time()
    res = pipeline.run(epochs, cfg, out_dir=str(out_dir), progress=print)
    print(f"done in {time.time()-t:.1f}s")
    for k, iv in enumerate(res["intervals"], 1):
        truth = synth.true_erosion_litres(stages[k])
        print(f"{iv['to']}: erosion {iv['erosion_vol_L']:.2f} L (truth {truth:.2f}), max depth {iv['max_depth_mm']:.1f} mm, "
              f"gullies {iv['n_gullies']}, collapses {iv['n_collapses']}, risk {iv['risk']}, noise {iv['noise_mm']:.2f} mm")

        assert iv["to"] == f"T{k}"
        for key in ("erosion_vol_L", "max_depth_mm", "noise_mm"):
            assert math.isfinite(iv[key]) and iv[key] >= 0
        # Thresholding suppresses 11-17% of known erosion on these seeded epochs.
        assert math.isclose(iv["erosion_vol_L"], truth, rel_tol=0.25)
        zones = {z["name"]: z for z in iv["zones"]}
        assert len(iv["zones"]) == 2
        bare = zones["bare (control)"]["erosion_L_per_m2"]
        protected = zones["mulch/mesh"]
        assert math.isfinite(bare) and 0 <= protected["erosion_L_per_m2"] < bare * 0.6
        assert 40 < protected["reduction_vs_control_pct"] <= 100
    assert len(res["intervals"]) == len(stages) - 1
    assert len(res["epochs"]) == len(stages)
    for epoch in res["epochs"]:
        align = epoch["align"]
        assert align["n_markers"] >= 3 and 0 < align["scale"] < math.inf
        assert 0 <= align["rmse_mm"] < 3


def test_synth_pipeline_accuracy(tmp_path):
    run_check(tmp_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir")
    args = parser.parse_args()
    if args.out_dir:
        run_check(args.out_dir)
    else:
        with tempfile.TemporaryDirectory() as folder:
            run_check(folder)
