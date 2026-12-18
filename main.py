"""
CS362 - Artificial Intelligence | Final Project - Phase 1
Data understanding, preprocessing & exploratory data analysis (EDA)

Runs the three parts in order:
    Part A - Melbourne cleaning          (src/part_a_melbourne_cleaning.py)
    Part B - Melbourne EDA & features    (src/part_b_melbourne_eda.py)
    Part C - Bank Marketing              (src/part_c_bank.py)

Usage:  python main.py
Results: outputs/figures/*.png, outputs/melbourne_clean.csv, outputs/bank_clean.csv,
         outputs/phase1_stats.json
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
warnings.filterwarnings("ignore")

from utils import STATS, FIG_DIR, save_stats              # noqa: E402
import part_a_melbourne_cleaning as part_a                # noqa: E402
import part_b_melbourne_eda as part_b                     # noqa: E402
import part_c_bank as part_c                              # noqa: E402


def main():
    mel_clean = part_a.run()
    part_b.run(mel_clean)
    part_c.run()

    save_stats()
    print("\n" + "=" * 78)
    print("DONE  | Melbourne final:", STATS["mel_final_shape"], "| Bank final:", STATS["bank_final_shape"])
    print(f"      | {len(list(FIG_DIR.glob('*.png')))} charts saved in outputs/figures/")


if __name__ == "__main__":
    main()
