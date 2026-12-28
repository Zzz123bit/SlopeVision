"""Read camera photos upright, including Windows paths with non-ASCII names."""
import os

import cv2
import numpy as np
from PIL import Image, ImageOps


PHOTO_EXTENSIONS = (".jpg", ".jpeg", ".png")


def list_images(folder):
    """Return the same supported, top-level files for every reconstruction backend."""
    with os.scandir(folder) as entries:
        return sorted(e.path for e in entries if not e.name.startswith(".")
                      and e.name.lower().endswith(PHOTO_EXTENSIONS) and e.is_file())


def read_rgb(path):
    """Return a detached upright RGB PIL image. Leave source data and metadata untouched."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), rgba)
    return image if image.mode == "RGB" else image.convert("RGB")


def read_bgr(path):
    """OpenCV-compatible reader, including the usual None on a bad image."""
    try:
        return cv2.cvtColor(np.asarray(read_rgb(path)), cv2.COLOR_RGB2BGR)
    except (OSError, ValueError):
        return None
