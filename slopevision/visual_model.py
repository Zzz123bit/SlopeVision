"""CPU inference for a user-provided SlopeWatch ONNX model."""

from pathlib import Path
from threading import Lock

import cv2
import numpy as np


INPUT_SIDE = 256
CLASS_COUNT = 5


def load_segmenter(model_path):
    """Return an RGB uint8 image -> uint8 class mask predictor."""
    try:
        path = Path(model_path)
        model = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot read SlopeWatch ONNX model: {model_path}") from exc

    try:
        net = cv2.dnn.readNetFromONNX(model)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    except cv2.error as exc:
        raise ValueError(f"Cannot load SlopeWatch ONNX model: {path}") from exc
    lock = Lock()

    def predict(image):
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.ndim != 3 or image.shape[2] != 3 or image.size == 0):
            raise ValueError("SlopeWatch segmentation expects a nonempty H×W×3 RGB uint8 image")

        height, width = image.shape[:2]
        scale = INPUT_SIDE / max(height, width)
        resized_width = max(1, round(scale * width))
        resized_height = max(1, round(scale * height))
        x = (INPUT_SIDE - resized_width) // 2
        y = (INPUT_SIDE - resized_height) // 2
        region = np.s_[y:y + resized_height, x:x + resized_width]
        square = np.zeros((INPUT_SIDE, INPUT_SIDE, 3), dtype=np.uint8)
        square[region] = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        tensor = cv2.dnn.blobFromImage(square, scalefactor=1 / 255)
        try:
            with lock:
                net.setInput(tensor)
                logits = net.forward()
        except cv2.error as exc:
            raise ValueError(f"SlopeWatch ONNX inference failed for {path}: {exc.err}") from exc

        if logits.shape != (1, CLASS_COUNT, INPUT_SIDE, INPUT_SIDE) or not np.isfinite(logits).all():
            raise ValueError("SlopeWatch ONNX model must output finite 1×5×256×256 logits")
        # Resize scores before classification and keep memory proportional to one photo channel.
        best = cv2.resize(logits[0, 0][region], (width, height), interpolation=cv2.INTER_LINEAR)
        labels = np.zeros((height, width), dtype=np.uint8)
        for class_id in range(1, CLASS_COUNT):
            score = cv2.resize(logits[0, class_id][region], (width, height), interpolation=cv2.INTER_LINEAR)
            labels[score > best] = class_id
            np.maximum(best, score, out=best)
        return labels

    return predict
