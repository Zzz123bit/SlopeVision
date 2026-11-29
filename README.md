# 坡镜智安 SlopeVision

Photos of a lab slope model, taken at several times -> metric 3D -> erosion / deposition / gully / collapse maps -> report.

## Framework

![Framework](docs/images/framework.png)

A marker board is what makes the result metric: every epoch is reconstructed in its own arbitrary frame, and the eight
ArUco centres give the similarity transform (scale included) into one board frame. From there the pipeline is
`recon.py` (per-epoch point cloud) -> `align.py` (marker frame + trimmed ICP) -> `dem.py` (slope plane, 5 mm grid) ->
`register.py` (stable-zone constrained drift correction) -> `change.py` + `semantic.py` (differencing, noise threshold,
gullies, collapses, per-zone volumes) -> `viz.py` (figures and the self-contained report). `service.py` exposes that same
chain as a CLI, a REST API and the web page.

## Install

Python 3.12 (the version this was developed on). A CUDA GPU is only needed for the default VGGT backend — everything after
reconstruction (DEM, change detection, gully / collapse analysis, report) runs on CPU.
```
pip install -r requirements.txt
```
Then pick a reconstruction backend (only one is needed):
- **vggt** — default, needs PyTorch with CUDA. Clone the official repo next to this one and install it editable:
  ```
  git clone https://github.com/facebookresearch/vggt
  pip install --no-deps -e ./vggt
  pip install einops safetensors huggingface_hub
  ```
  Weights `facebook/VGGT-1B` download automatically on first use. An 8 GB GPU fits ~6 images per epoch (`--max-images`).
- **colmap** — CPU, no weights, accurate but sparser coverage: `pip install pycolmap`
- **omega** — gated weights: accept the licence on `facebook/VGGT-Omega`, then `huggingface-cli login`

`--backend npz` replays a reconstruction you already saved as per-epoch `.npz` files (`points` / `colors` / `markers`),
so the analysis can be re-run without repeating reconstruction and without a GPU.

## Demo
**<https://zzz123bit.github.io/SlopeVision/>** — a collection of generated reports (interactive 3D, photo-textured, and the
early flat version), straight HTML, no install and no backend.

Run the same thing locally (no photos, no GPU):
```
python -m uvicorn slopevision.api:app --port 8000     # then open http://localhost:8000 and click "运行模拟演示"
python test_synth.py                                  # CLI self-test with ground truth
```
The page ships six example runs: four synthetic scenarios (rain erosion, light rain, reconstruction drift, failed
calibration) plus two photo runs over the bundled `examples/rendered_close` (VGGT needs a GPU; COLMAP + SGBM is CPU).

The 3D panel colours the point cloud with the **original photo texture** the reconstruction came from, so you are
looking at the reconstructed scene rather than a height map; a dropdown switches to elevation shading. Plotly is
shipped inside `web/` instead of being loaded from a CDN, so the page works on a venue with no internet.

![Web UI](docs/images/web_ui.png)

## Output

The `标准降雨冲刷过程` example — 4 epochs over 1.5 h, three gullies, one local collapse, bare soil on the left half of the
slope and a protected cover on the right half:

<p align="center">
  <img src="docs/images/change_map.png" width="46%">
  <img src="docs/images/timeline.png" width="52%">
</p>

Every run writes `report.html` next to its figures and `results.json`. The report opens with two interactive
panels - the photo-textured reconstruction with an epoch slider, and the same surface coloured by elevation
change with the detected gullies and collapses marked - then the static maps. Plotly is embedded, so the
report stays one self-contained file (~8 MB) that works offline; WebGL is needed to see the 3D panels.

![Report](docs/images/report_overview.png)

## Validation

![Validation layers](docs/images/validation.png)

Four layers, each answering a different question, and each labelled with what it does **not** cover:

| Layer | Answers | Status |
|---|---|---|
| Synthetic baseline (no reconstruction) | How much error does the analysis chain itself carry? ~15% of the volume | done |
| Rendered scene, two backends | How large is the reconstruction error? VGGT −91.3% / 7.5 mm at 100% coverage; COLMAP −47.8% / 3.2 mm at 41% | done |
| Real soil-box trial | Absolute accuracy on real soil, against sediment-trap weighing | pending |
| Third-party open data | Does the chain run on data someone else collected? It does; the frame times are unknown, so accuracy stays unclaimed | ran end to end |

Two layers are complete, one ran end to end without establishing accuracy, and the real-soil trial is still
pending. Every figure above is labelled with the data it came from; nothing here claims real-soil accuracy yet.

## Benchmark

`bench/benchmark.py` runs the same session through several reconstruction backends and scores the numbers
against ground truth that does not come from the reconstruction, printing a table plus figures and an Excel
sheet. A synthetic baseline needs neither photos nor a GPU:

```
python bench/benchmark.py --synth --out bench/runs/synth
```

The point is not a good-looking accuracy number: it is knowing **where the error comes from**. The synthetic
run separates the analysis chain's own error (thresholding and 5 mm rasters eat roughly 15% of the volume)
from reconstruction error, and the photo run shows the two backends failing in different ways. Real-data
usage, the truth-file format and how to fill it from the lab protocol are in [bench/README.md](bench/README.md).

## Real data workflow
1. `python make_markers.py` -> print `markers_sheet.png` at 100% scale. Glue the 8 markers on a rigid frame
   around the soil box (not on the soil). Measure each marker CENTRE (m) and edit `layout_template.json` -> `layout.json`.
2. Photo folders, one per epoch, name = `<label>_<hours>h`:
   `data/s1/T0_0h/*.jpg`, `data/s1/T1_0.5h/*.jpg` ... 12-16 photos each, orbit the slope, ~70% overlap, >=3 markers visible
   in several photos, fixed lighting, matte soil (no standing water: pause rain and drain before shooting).
   Check a folder before a full run: `python check_photos.py data/s1/T0_0h --layout layout.json` (`--all` walks every epoch).
3. Process: web UI (照片目录 field) or
   `python -m slopevision.cli run --root data/s1 --layout layout.json [--backend vggt|colmap|omega|npz]`
4. API: `POST /api/demo/synthetic`, `POST /api/jobs/folder {root, layout}`, `GET /api/jobs/{id}`, `GET /api/jobs/{id}/file/report.html`. Docs at `/docs`.

## Pipeline
VGGT (feed-forward point maps) -> ArUco centres triangulated from the point maps -> Umeyama similarity to the marker frame
(gives metric scale) -> trimmed ICP polish to epoch 0 -> slope-plane frame (RANSAC) -> DEM -> difference with robust noise
threshold -> erosion/deposition regions, skeleton-based gully length/width, compact-collapse detection, per-zone protection
comparison, deformation-rate map, rule-based triage, HTML report.

## License
MIT — see [LICENSE](LICENSE). Third-party code (VGGT, VGGT-Omega) is not vendored here and keeps its own licence.
