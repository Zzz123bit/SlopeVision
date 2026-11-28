"""Does stable-zone non-rigid registration help? Epochs get a different smooth drift (simulated reconstruction error).
Compares register_mode off / stable / nonrigid against known truth. Run: python test_drift.py"""
from slopevision import pipeline, synth

stages = [0.0, 0.5, 1.0]
drift = [0.000, 0.008, -0.006]          # metres of bowl/twist drift per epoch (relative to baseline)


def epochs():
    out = []
    for k, s in enumerate(stages):
        e = synth.make_epoch(s, seed=10 + k, rotate=False)
        e = synth.add_drift(e, amp=drift[k])
        e = synth.pose_randomize(e, seed=100 + k)
        e.update(name=f"T{k}", time_h=k * 0.5)
        out.append(e)
    return out


for mode in ["off", "stable", "nonrigid"]:
    cfg = {"markers": synth.marker_layout(), "cell": 0.005, "register_mode": mode,
           "zones": [{"name": "bare (control)", "box": [0, 0.5, 0, 1], "control": True},
                     {"name": "mulch/mesh", "box": [0.5, 1, 0, 1], "control": False}]}
    r = pipeline.run(epochs(), cfg, out_dir=f"workspace/drift_{mode}")
    iv = r["intervals"][-1]
    truth = synth.true_erosion_litres(stages[-1])
    reg = r["epochs"][-1]["registration"]
    print(f"{mode:9s} erosion {iv['erosion_vol_L']:.2f} L (truth {truth:.2f}) | deposition {iv['deposition_vol_L']:.2f} L | "
          f"noise {iv['noise_mm']:.2f} mm thr {iv['thr_mm']:.1f} mm | gullies {iv['n_gullies']} collapses {iv['n_collapses']} | "
          f"rms {reg.get('rms_before_mm')} -> {reg.get('rms_after_mm')} stable_frac {reg.get('stable_fraction')}")
    print("          fusion:", {k: round(v['volume_L'], 2) for k, v in iv["fusion"]["by_class"].items()})
