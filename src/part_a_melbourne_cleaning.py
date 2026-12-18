"""
PART A - Melbourne Housing: understanding & cleaning

Regression task: predict the sale price (AUD) of a property in Melbourne.
Steps: A1 load -> A2 missing values -> A3 missing target -> A4 duplicates ->
       A5 dates -> A6 inconsistent text -> A7 impossible values -> A8 imputation
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from fuzzywuzzy import process, fuzz

from utils import DATA_DIR, STATS, section, save_fig


def fill_group_median(df, col, groups):
    """Fill NaN in `col` with the median of each group (groups tried in order),
    then with the overall median for anything still missing."""
    for g in groups:
        df[col] = df[col].fillna(df.groupby(g)[col].transform("median"))
    df[col] = df[col].fillna(df[col].median())


def run():
    # ------------------------------------------------------------------ A1
    section("A1. Load the data and take a first look")
    mel_raw = pd.read_csv(DATA_DIR / "Melbourne_housing_FULL.csv")
    mel = mel_raw.copy()              # keep the raw data untouched for comparison
    print("Shape (rows, columns):", mel.shape)
    STATS["mel_raw_rows"], STATS["mel_raw_cols"] = mel.shape
    print("\nData types (Postcode is a number but really a category):")
    print(mel.dtypes.to_string())
    print("\nStatistics of the numeric columns:")
    print(mel.describe().T.round(2).to_string())
    # Observations: Price is right-skewed (mean > median); YearBuilt has impossible
    # values (1196, 2106); BuildingArea has zeros; Bedroom2 repeats Rooms; Date is text.

    # ------------------------------------------------------------------ A2
    section("A2. Missing values overview")
    missing = mel.isna().sum()
    missing_pct = (missing / len(mel) * 100).round(1)
    missing_table = pd.DataFrame({"missing": missing, "percent": missing_pct})
    missing_table = missing_table[missing_table.missing > 0].sort_values("percent", ascending=False)
    STATS["mel_missing_pct_raw"] = missing_table.percent.to_dict()
    print(missing_table.to_string())

    plot_table = missing_table[missing_table.percent >= 0.1]   # 1-3 missing rows are too small to see
    plt.figure(figsize=(9, 4.2))
    sns.barplot(x=plot_table.percent, y=plot_table.index, color="#4C72B0")
    plt.xlabel("% of rows missing"); plt.ylabel("")
    plt.title("Melbourne – missing values per column (raw data)")
    save_fig("mel_01_missing")
    # WHY missing: data scraped from listings; many sales did not publish price,
    # building area or year built -> mostly "not recorded", not random typos.

    # ------------------------------------------------------------------ A3
    section("A3. Rows with a missing target (Price) -> drop")
    # WHY: Price is the answer the model learns. Filling it would create fake labels.
    before = len(mel)
    mel = mel.dropna(subset=["Price"])
    STATS["mel_price_missing"] = before - len(mel)
    print(f"Dropped {before - len(mel):,} rows without Price -> {len(mel):,} rows remain")
    print("Missing after the drop:",
          mel[["CouncilArea", "Regionname", "Propertycount", "Distance", "Postcode"]].isna().sum().to_dict())

    # ------------------------------------------------------------------ A4
    section("A4. Duplicate records")
    # WHY address + suburb + date: a property cannot be sold twice on the same day.
    exact = mel.duplicated().sum()
    same_sale = mel.duplicated(subset=["Address", "Suburb", "Date"]).sum()
    print("Exact duplicates:", exact, "| Same address + date:", same_sale)
    print(mel[mel.duplicated(subset=["Address", "Suburb", "Date"], keep=False)]
          [["Suburb", "Address", "Date", "Price", "Rooms", "Type"]].to_string())
    mel = mel.drop_duplicates(subset=["Address", "Suburb", "Date"], keep="first")
    STATS["mel_duplicates_removed"] = int(same_sale)
    print("Rows after removing duplicates:", len(mel))

    # ------------------------------------------------------------------ A5
    section("A5. Parsing dates (Lab 5)")
    # WHY dayfirst=True: Australian dates are day/month/year (3/12/2016 = 3 December).
    print("Before:", mel["Date"].dtype, "->", mel["Date"].head(3).tolist())
    mel["Date"] = pd.to_datetime(mel["Date"], dayfirst=True, errors="coerce")
    print("After :", mel["Date"].dtype, "| failed to parse:", mel["Date"].isna().sum())
    print("Sales period:", mel["Date"].min().date(), "->", mel["Date"].max().date())
    STATS["mel_date_min"], STATS["mel_date_max"] = str(mel["Date"].min().date()), str(mel["Date"].max().date())

    # Check (Lab 5): days above 12 prove that days and months were not swapped.
    plt.figure(figsize=(9, 3.8))
    sns.histplot(mel["Date"].dt.day, bins=31, color="#55A868")
    plt.xlabel("Day of the month"); plt.title("Melbourne – parsed Date check: day of the month (1–31)")
    save_fig("mel_02_date_check")

    # A model cannot use a raw date, so extract numbers from it
    mel["SaleYear"] = mel["Date"].dt.year
    mel["SaleMonth"] = mel["Date"].dt.month

    # ------------------------------------------------------------------ A6
    section("A6. Inconsistent data entry (Lab 5)")
    text_cols = ["Suburb", "SellerG", "CouncilArea", "Regionname"]
    before_unique = {c: mel[c].nunique() for c in text_cols}
    for c in text_cols:
        mel[c] = mel[c].str.lower().str.strip()        # 'Croydon' and 'croydon ' -> 'croydon'
    after_unique = {c: mel[c].nunique() for c in text_cols}
    print(pd.DataFrame({"unique before": before_unique, "unique after lower/strip": after_unique}).to_string())
    STATS["mel_text_unique"] = {"before": before_unique, "after": after_unique}

    # Fuzzy matching: list suburb names that are >= 90% similar
    suburbs = mel["Suburb"].unique()
    pairs = []
    for s in suburbs:
        for match, score in process.extract(s, suburbs, limit=3, scorer=fuzz.token_sort_ratio)[1:]:
            if score >= 90 and s < match:
                pairs.append((s, match, score))
    print("\nMost similar suburb names:")
    print(pd.DataFrame(pairs, columns=["suburb", "closest match", "similarity"]).to_string())
    # DECISION: these are genuinely different suburbs (north melbourne != port melbourne),
    # so nothing is merged. Fuzzy matching only suggests candidates; a human must confirm.

    # ------------------------------------------------------------------ A7
    section("A7. Impossible values -> missing")
    invalid = {
        # Melbourne was founded in 1835 and the data ends in 2018
        "YearBuilt": (mel["YearBuilt"] < 1800) | (mel["YearBuilt"] > 2018),
        # a sold home cannot have zero floor area / zero bathrooms
        "BuildingArea": mel["BuildingArea"] == 0,
        "Bathroom": mel["Bathroom"] == 0,
        # a house stands on land; 0 is valid for units, which share the land
        "Landsize (houses)": (mel["Landsize"] == 0) & (mel["Type"] == "h"),
    }
    for name, mask in invalid.items():
        col = name.split(" ")[0]
        print(f"{name:20s}: {int(mask.sum()):4d} invalid values set to NaN")
        mel.loc[mask, col] = np.nan
    STATS["mel_invalid"] = {k: int(v.sum()) for k, v in invalid.items()}

    # ------------------------------------------------------------------ A8
    section("A8. Handling the remaining missing values")
    # WHY not dropna(): it would delete about two-thirds of the rows.
    print("Rows that would survive dropna():", len(mel.dropna()), "of", len(mel),
          f"({len(mel.dropna()) / len(mel):.0%})")
    STATS["mel_rows_if_dropna"] = len(mel.dropna())

    mel = mel.drop(columns=["Bedroom2"])        # correlation 0.95 with Rooms -> redundant

    # Missing-indicator flags BEFORE filling (1 = the value was estimated)
    mel["BuildingArea_missing"] = mel["BuildingArea"].isna().astype(int)
    mel["YearBuilt_missing"] = mel["YearBuilt"].isna().astype(int)

    # Grouped medians: similar properties are the best guess for each other
    fill_group_median(mel, "Bathroom", [["Type", "Rooms"], ["Type"]])
    fill_group_median(mel, "Car", [["Type", "Rooms"], ["Type"]])
    fill_group_median(mel, "Landsize", [["Type"]])
    fill_group_median(mel, "BuildingArea", [["Type", "Rooms"], ["Type"]])
    fill_group_median(mel, "YearBuilt", [["Suburb"], ["Type"]])          # suburbs built in the same era
    fill_group_median(mel, "Lattitude", [["Suburb"], ["Regionname"]])    # homes in a suburb are close
    fill_group_median(mel, "Longtitude", [["Suburb"], ["Regionname"]])
    # NOTE (data leakage): in Phase 2 these medians are computed on the TRAINING set only,
    # inside a scikit-learn Pipeline, so no test information leaks into training.

    print("Remaining missing values:", int(mel.isna().sum().sum()))
    print("Shape after cleaning:", mel.shape)
    STATS["mel_rows_clean"] = len(mel)
    return mel


if __name__ == "__main__":
    run()
