# 坡镜智安 SlopeVision

Photos of a lab slope model, taken at several times -> metric 3D -> erosion / deposition / gully / collapse maps -> report.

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
3. Process: web UI (照片目录 field) or
   `python -m slopevision.cli run --root data/s1 --layout layout.json`
4. API: `POST /api/demo/synthetic`, `POST /api/jobs/folder {root, layout}`, `GET /api/jobs/{id}`, `GET /api/jobs/{id}/file/report.html`. Docs at `/docs`.

## Pipeline
VGGT (feed-forward point maps) -> ArUco centres triangulated from the point maps -> Umeyama similarity to the marker frame
(gives metric scale) -> trimmed ICP polish to epoch 0 -> slope-plane frame (RANSAC) -> DEM -> difference with robust noise
threshold -> erosion/deposition regions, skeleton-based gully length/width, compact-collapse detection, per-zone protection
comparison, deformation-rate map, rule-based triage, HTML report.
