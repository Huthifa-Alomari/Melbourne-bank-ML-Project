"""
PART B - Melbourne Housing: target normalization, EDA, outliers, feature selection,
         encoding and scaling

Input : the cleaned Melbourne DataFrame from Part A
Output: outputs/melbourne_clean.csv  (encoded, NOT scaled - scaling is re-fitted on the
        training set in Phase 2 to avoid data leakage)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from utils import OUT_DIR, STATS, section, save_fig, iqr_outliers

TYPE_NAMES = {"h": "House", "t": "Townhouse", "u": "Unit/apartment"}


def run(mel):
    mel = mel.copy()

    # ------------------------------------------------------------------ B1
    section("B1. Target variable Price - distribution and normalization (Lab 4)")
    # WHY: Linear Regression works best with a roughly normal target; Price is right-skewed.
    # Box-Cox needs strictly positive values - prices are always > 0, so it can be used.
    price = mel["Price"]
    log_price = np.log1p(price)
    boxcox_price, bc_lambda = stats.boxcox(price)
    STATS["mel_price"] = {"mean": float(price.mean()), "median": float(price.median()),
                          "min": float(price.min()), "max": float(price.max()),
                          "skew_raw": float(price.skew()), "skew_log": float(log_price.skew()),
                          "skew_boxcox": float(pd.Series(boxcox_price).skew()), "boxcox_lambda": float(bc_lambda)}
    print(f"Skewness - raw: {price.skew():.2f} | log: {log_price.skew():.2f} | "
          f"Box-Cox: {pd.Series(boxcox_price).skew():.2f} (lambda = {bc_lambda:.3f})")

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    sns.histplot(price / 1e6, bins=60, ax=ax[0], color="#C44E52"); ax[0].set(title="Raw Price", xlabel="Price (million AUD)")
    sns.histplot(log_price, bins=60, ax=ax[1], color="#4C72B0"); ax[1].set(title="log(1 + Price)", xlabel="log price")
    sns.histplot(boxcox_price, bins=60, ax=ax[2], color="#55A868"); ax[2].set(title=f"Box-Cox (λ={bc_lambda:.2f})", xlabel="transformed price")
    plt.suptitle("Melbourne – target distribution before and after normalization", y=1.03)
    save_fig("mel_03_price_distribution")

    # DECISION: keep Price (AUD) and add LogPrice. Phase 2 trains on LogPrice and converts
    # predictions back with expm1().
    mel["LogPrice"] = log_price

    # ------------------------------------------------------------------ B2
    section("B2. Exploratory Data Analysis")
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    sns.boxplot(data=mel, x=mel["Type"].map(TYPE_NAMES), y=price / 1e6, ax=ax[0], showfliers=False,
                order=["House", "Townhouse", "Unit/apartment"])
    ax[0].set(title="Price by property type", xlabel="", ylabel="Price (million AUD)")
    region_med = mel.groupby("Regionname")["Price"].median().sort_values() / 1e6
    region_med.index = region_med.index.str.title()
    region_med.plot.barh(ax=ax[1], color="#8172B2")
    ax[1].set(title="Median price by region", xlabel="Median price (million AUD)", ylabel="")
    save_fig("mel_04_price_type_region")
    STATS["mel_median_by_type"] = mel.groupby("Type")["Price"].median().to_dict()
    STATS["mel_median_by_region"] = (region_med * 1e6).to_dict()
    print("Median price by type:", STATS["mel_median_by_type"])
    # INSIGHT: houses are the most expensive, units the cheapest; Southern Metropolitan is the
    # most expensive region -> Type and Regionname are important features.

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    sample = mel.sample(6000, random_state=42)         # sample to keep the scatter readable
    sns.scatterplot(data=sample, x="Distance", y=sample["Price"] / 1e6, hue=sample["Type"].map(TYPE_NAMES),
                    alpha=0.35, s=12, ax=ax[0])
    ax[0].set(title="Price vs distance from the CBD", xlabel="Distance (km)", ylabel="Price (million AUD)")
    sns.boxplot(data=mel[mel["Rooms"] <= 7], x="Rooms", y="Price", showfliers=False, ax=ax[1], color="#64B5CD")
    ax[1].set(title="Price by number of rooms (1–7)", ylabel="Price (AUD)")
    ax[1].yaxis.set_major_formatter(lambda v, _: f"{v / 1e6:.1f}M")
    save_fig("mel_05_distance_rooms")
    # INSIGHT: price falls with distance from the CBD and rises with rooms up to about 5-6.

    monthly = mel.set_index("Date").resample("MS")["Price"].agg(["median", "count"])
    fig, ax1 = plt.subplots(figsize=(12, 3.8))
    ax1.bar(monthly.index, monthly["count"], width=20, color="#CCCCCC", label="number of sales")
    ax1.set_ylabel("Sales per month")
    ax2 = ax1.twinx()
    ax2.plot(monthly.index, monthly["median"] / 1e6, color="#C44E52", marker="o", label="median price")
    ax2.set_ylabel("Median price (M AUD)")
    plt.title("Melbourne – sales volume and median price over time")
    save_fig("mel_06_time")

    # ------------------------------------------------------------------ B3
    section("B3. Outliers (IQR rule + a decision per column)")
    num_cols = ["Price", "Rooms", "Distance", "Bathroom", "Car", "Landsize", "BuildingArea", "YearBuilt", "Propertycount"]
    out_table = pd.DataFrame({"IQR outliers": {c: iqr_outliers(mel[c]) for c in num_cols},
                              "max": mel[num_cols].max().round(1)})
    print(out_table.to_string())
    STATS["mel_iqr_outliers"] = out_table["IQR outliers"].to_dict()

    # Price: KEEP - expensive homes are real; the log transform limits their influence.
    # Landsize/BuildingArea: data-entry errors (433,014 m2 of land, a 1 m2 building) -> cap at 1st-99th pct.
    # Rooms/Car/Bathroom: 6-7 rooms are real, only the absurd tail (16 rooms) is capped at 99.9th pct.
    cap_rules = {"Landsize": (0.01, 0.99), "BuildingArea": (0.01, 0.99),
                 "Rooms": (0.0, 0.999), "Car": (0.0, 0.999), "Bathroom": (0.0, 0.999)}
    before_cap = mel[list(cap_rules)].copy()
    caps = {}
    for c, (q_lo, q_hi) in cap_rules.items():
        lo, hi = mel[c].quantile([q_lo, q_hi])
        caps[c] = (float(lo), float(hi))
        mel[c] = mel[c].clip(lower=lo, upper=hi)      # capping keeps the row, limits the value
    STATS["mel_caps"] = caps
    print("Capping limits (lower, upper):", {k: tuple(round(x, 1) for x in v) for k, v in caps.items()})

    fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
    sns.boxplot(x=before_cap["Landsize"], ax=ax[0], color="#C44E52"); ax[0].set(title="Landsize before capping", xlabel="m²")
    sns.boxplot(x=mel["Landsize"], ax=ax[1], color="#55A868"); ax[1].set(title="Landsize after capping (1st–99th pct)", xlabel="m²")
    save_fig("mel_07_outliers_landsize")

    # ------------------------------------------------------------------ B4
    section("B4. Feature selection")
    corr = mel.select_dtypes("number").corr()["LogPrice"].drop(["LogPrice", "Price"]).sort_values()
    STATS["mel_corr_logprice"] = corr.round(3).to_dict()
    print("Correlation with log(Price):\n" + corr.round(3).to_string())
    plt.figure(figsize=(8, 5))
    corr.plot.barh(color=["#C44E52" if v < 0 else "#4C72B0" for v in corr])
    plt.title("Melbourne – correlation of numeric features with log(Price)"); plt.xlabel("Pearson correlation")
    save_fig("mel_08_corr_bar")

    heat_cols = ["LogPrice", "Rooms", "Bathroom", "Car", "BuildingArea", "Landsize", "Distance",
                 "YearBuilt", "Lattitude", "Longtitude", "Propertycount"]
    plt.figure(figsize=(9, 7))
    sns.heatmap(mel[heat_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True, cbar_kws={"shrink": .7})
    plt.title("Melbourne – correlation heatmap")
    save_fig("mel_09_heatmap")

    # Address: unique identifier. Suburb (343) / SellerG (345): too many categories, location is
    # already in Distance, coordinates and Regionname. Postcode / CouncilArea: repeat the location.
    # Date: replaced by SaleYear and SaleMonth. Correlation is only linear, so weak features stay.
    drop_cols = ["Address", "Suburb", "SellerG", "Postcode", "CouncilArea", "Date"]
    mel_model = mel.drop(columns=drop_cols)
    print("Selected columns:", mel_model.columns.tolist())

    # ------------------------------------------------------------------ B5
    section("B5. Encoding categorical variables (one-hot)")
    # Type (3), Method (5 among priced sales) and Regionname (8) have no natural order -> one-hot.
    # drop_first=True avoids the dummy-variable trap (perfect multicollinearity) for Linear Regression.
    mel_encoded = pd.get_dummies(mel_model, columns=["Type", "Method", "Regionname"], drop_first=True, dtype=int)
    print("Shape after one-hot encoding:", mel_encoded.shape)
    STATS["mel_final_shape"] = list(mel_encoded.shape)

    # ------------------------------------------------------------------ B6
    section("B6. Scaling and normalization (Lab 4)")
    # Min-max -> range 0-1 (shape unchanged). Standardization -> mean 0, std 1.
    # Needed for regularized Linear Regression, KNN, SVM; tree models do not need it.
    demo = mel[["Distance", "Landsize"]]
    mm = pd.DataFrame(MinMaxScaler().fit_transform(demo), columns=demo.columns)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
    sns.histplot(demo["Distance"], bins=50, ax=ax[0], color="#C44E52"); ax[0].set(title="Distance – original (km)")
    sns.histplot(mm["Distance"], bins=50, ax=ax[1], color="#55A868"); ax[1].set(title="Distance – min-max scaled (0–1)")
    save_fig("mel_10_minmax")
    print("Min-max scaled range:\n" + mm.describe().loc[["min", "max"]].to_string())

    scale_cols = ["Rooms", "Distance", "Bathroom", "Car", "Landsize", "BuildingArea", "YearBuilt",
                  "Lattitude", "Longtitude", "Propertycount", "SaleYear", "SaleMonth"]
    mel_scaled = mel_encoded.copy()
    mel_scaled[scale_cols] = StandardScaler().fit_transform(mel_scaled[scale_cols])
    print("After standardization (mean, std):\n" +
          mel_scaled[scale_cols].describe().loc[["mean", "std"]].round(2).to_string())

    # Save the encoded, UNSCALED data - the scaler is re-fitted on the training set in Phase 2.
    mel_encoded.to_csv(OUT_DIR / "melbourne_clean.csv", index=False)
    print("Saved outputs/melbourne_clean.csv", mel_encoded.shape)
    return mel_encoded


if __name__ == "__main__":
    from part_a_melbourne_cleaning import run as clean_melbourne
    run(clean_melbourne())
