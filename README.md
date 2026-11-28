# 坡镜智安 SlopeVision

Photos of a lab slope model, taken at several times -> metric 3D -> erosion / deposition / gully / collapse maps -> report.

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

`--backend npz` replays a pre-computed reconstruction; that is what the bundled `examples/` run uses.

## Run (no photos needed)
```
python -m uvicorn slopevision.api:app --port 8000     # then open http://localhost:8000 and click "运行模拟演示"
python test_synth.py                                  # CLI self-test with ground truth
```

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
