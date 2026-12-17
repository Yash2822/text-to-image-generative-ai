"""Pytest-wide environment setup.

The data-visualization tests write PNG files and do not require an interactive
window. Select Matplotlib's non-interactive Agg backend before test modules
import matplotlib.pyplot. This keeps tests independent of a local Tk/Tcl
installation and does not change the application's runtime backend.
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg", force=True)
