"""Generate a printable ArUco sheet (PNG, A4 @ 300 dpi) and an editable layout template.

python make_markers.py            -> markers_sheet.png (8 markers, 60 mm) + layout_template.json
Print at 100% scale (no 'fit to page'), cut out, glue the markers to the rigid frame / board AROUND the slope
(NOT on the soil: they must not move or get washed). Measure each marker CENTRE with a ruler in the board
frame (x right, y down-slope, z up, origin = any fixed corner, millimetres -> metres) and write it into the layout.
"""
import json
import cv2
import numpy as np

SIZE_MM, N, DPI = 60, 8, 300
px = int(SIZE_MM / 25.4 * DPI)
d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
sheet = np.full((int(297 / 25.4 * DPI), int(210 / 25.4 * DPI)), 255, np.uint8)
gap = int(10 / 25.4 * DPI)
for i in range(N):
    m = cv2.aruco.generateImageMarker(d, i, px)
    r, c = divmod(i, 2)
    y, x = gap + r * (px + gap), gap + c * (px + gap) + 150
    sheet[y:y + px, x:x + px] = m
    cv2.putText(sheet, f"ID {i}  {SIZE_MM}mm", (x, y + px + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
cv2.imwrite("markers_sheet.png", sheet)
tpl = {"note": "marker CENTRE coordinates in metres in your frame; edit after measuring",
       "markers": {str(i): [round(0.1 * (i % 4), 3), round(0.1 * (i // 4), 3), 0.0] for i in range(N)},
       "config": {"marker_size": SIZE_MM / 1000, "cell": 0.005,
                  "zones": [{"name": "bare (control)", "box": [0, 0.5, 0, 1], "control": True},
                            {"name": "protected", "box": [0.5, 1, 0, 1], "control": False}]}}
json.dump(tpl, open("layout_template.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote markers_sheet.png, layout_template.json")
