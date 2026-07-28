"""Shared paths and plotting defaults."""
import sys
from pathlib import Path

# Stage banners and log lines contain non-ASCII. When stdout is a pipe (PowerShell's
# Tee-Object, a redirect, CI) Python drops from the console encoding to the locale
# code page, which is cp1252 on Windows, and printing raises UnicodeEncodeError.
# Every stage imports this module, so forcing UTF-8 here covers all of them.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):  # already detached, or not a TextIOWrapper
        pass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
OUTPUTS = ROOT / "outputs"

for _d in (DATA, FIGURES, OUTPUTS):
    _d.mkdir(exist_ok=True)

REPO_URL = "https://github.com/CCallahan308/IBM-Data-Science-Capstone-SpaceX"

# 200 DPI keeps text legible when a full-width figure is scaled into a 16:9 slide.
DPI = 200

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "figure.autolayout": False,
        "axes.titleweight": "bold",
    }
)


def save(fig, name: str) -> Path:
    path = FIGURES / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path.relative_to(ROOT)}")
    return path
