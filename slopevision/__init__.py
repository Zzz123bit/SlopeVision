"""SlopeVision (坡镜智安): low-cost multi-temporal 3D slope erosion inspection."""
import os

# Windows conda: torch and numpy/MKL each ship libiomp5md.dll and the process aborts (OMP Error #15).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
