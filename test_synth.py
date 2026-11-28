"""Pipeline self-test on synthetic data with known ground truth. Run: python test_synth.py"""
import time
from slopevision import pipeline, synth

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
res = pipeline.run(epochs, cfg, out_dir="workspace/synth_test", progress=print)
print(f"done in {time.time()-t:.1f}s")
for k, iv in enumerate(res["intervals"], 1):
    truth = synth.true_erosion_litres(stages[k])
    print(f"{iv['to']}: erosion {iv['erosion_vol_L']:.2f} L (truth {truth:.2f}), max depth {iv['max_depth_mm']:.1f} mm, "
          f"gullies {iv['n_gullies']}, collapses {iv['n_collapses']}, risk {iv['risk']}, noise {iv['noise_mm']:.2f} mm")
print([ (z['name'], round(z['erosion_L_per_m2'],2), z.get('reduction_vs_control_pct')) for z in res['intervals'][-1]['zones']])
print([e['align'] for e in res['epochs']])
