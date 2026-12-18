"""
Shared settings and helper functions used by all parts of the project.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # save charts to files without opening windows
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ------------------------------------------------------------------ paths
ROOT = Path(__file__).resolve().parents[1]      # the project folder
DATA_DIR = ROOT / "data" / "raw"                # the two original CSV files
OUT_DIR = ROOT / "outputs"                      # cleaned data + key numbers
FIG_DIR = OUT_DIR / "figures"                   # every chart used in the report
FIG_DIR.mkdir(parents=True, exist_ok=True)      # exist_ok: no error if it already exists

# ------------------------------------------------------------------ display settings
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 160)
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 110

# Key numbers collected while the code runs; saved to outputs/phase1_stats.json
# so the report quotes exactly the numbers the code produced.
STATS = {}


def section(title):
    """Print a clear heading in the terminal output."""
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def save_fig(name):
    """Save the current chart into outputs/figures/ and close it."""
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [chart saved] outputs/figures/{name}.png")


def iqr_outliers(s):
    """Number of values outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR] (the IQR rule)."""
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())


def save_stats():
    """Write the collected key numbers to outputs/phase1_stats.json."""
    with open(OUT_DIR / "phase1_stats.json", "w") as f:
        json.dump(STATS, f, indent=2, default=str)
