"""
PART C - Bank Marketing: understanding, cleaning, EDA, outliers, encoding,
         feature selection and scaling

Binary classification task: predict whether a client subscribes to a term deposit
(y = yes/no) after a phone campaign of a Portuguese bank (2008-2010).
Output: outputs/bank_clean.csv (encoded; scaling is re-fitted on the training set in Phase 2)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.feature_selection import mutual_info_classif

from utils import DATA_DIR, OUT_DIR, STATS, section, save_fig, iqr_outliers

CAT_COLS = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def run():
    # ------------------------------------------------------------------ C1
    section("C1. Load the data and take a first look")
    bank_raw = pd.read_csv(DATA_DIR / "bank-full.csv", sep=";")     # this file uses ';' not ','
    bank = bank_raw.copy()
    print("Shape:", bank.shape)
    STATS["bank_raw_rows"], STATS["bank_raw_cols"] = bank.shape
    print("\nData types (7 numeric + 10 categorical):")
    print(bank.dtypes.to_string())
    print("\nStatistics of the numeric columns:")
    print(bank.describe().T.round(2).to_string())

    # ------------------------------------------------------------------ C2
    section("C2. Missing values, hidden missing values and duplicates")
    # isna() finds nothing, but missing information hides in "unknown" and in pdays = -1.
    print("NaN values:", int(bank.isna().sum().sum()), "| duplicate rows:", int(bank.duplicated().sum()))
    unknown = (bank[CAT_COLS] == "unknown").sum()
    unknown = unknown[unknown > 0]
    unknown_pct = (unknown / len(bank) * 100).round(1)
    print(pd.DataFrame({"'unknown' count": unknown, "percent": unknown_pct}).to_string())
    STATS["bank_unknown_pct"] = unknown_pct.to_dict()
    print(f"pdays = -1 (never contacted before): {(bank.pdays == -1).mean():.1%}")
    STATS["bank_pdays_never_pct"] = float((bank.pdays == -1).mean() * 100)

    plt.figure(figsize=(8, 3.4))
    sns.barplot(x=unknown_pct.values, y=unknown_pct.index, color="#DD8452")
    plt.xlabel("% of rows equal to 'unknown'"); plt.ylabel(""); plt.title("Bank – hidden missing values ('unknown')")
    save_fig("bank_01_unknown")

    # poutcome = 'unknown' happens exactly when the client was never contacted before
    print("\npoutcome vs (pdays == -1):")
    print(pd.crosstab(bank["poutcome"], bank["pdays"] == -1, colnames=["pdays == -1"]).to_string())

    # ------------------------------------------------------------------ C3
    section("C3. The target variable - class imbalance")
    counts = bank["y"].value_counts()
    STATS["bank_target"] = counts.to_dict()
    STATS["bank_yes_pct"] = float((bank.y == "yes").mean() * 100)
    print(counts.to_string())
    plt.figure(figsize=(5.5, 3.8))
    ax = sns.countplot(data=bank, x="y", order=["no", "yes"], palette=["#4C72B0", "#55A868"])
    for p in ax.patches:
        ax.annotate(f"{p.get_height():,.0f}\n({p.get_height() / len(bank):.1%})",
                    (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom")
    plt.ylim(0, 46000); plt.title("Bank – target variable y (subscribed?)")
    save_fig("bank_02_target")
    # Only 11.7% said yes -> imbalanced. Always answering "no" is already 88.3% accurate, so
    # Phase 2 uses a stratified split and judges models by precision, recall and F1.

    # ------------------------------------------------------------------ C4
    section("C4. Handling the hidden missing values")
    # job (0.6%): replace with the mode - very few rows.
    job_mode = bank.loc[bank.job != "unknown", "job"].mode()[0]
    bank["job"] = bank["job"].replace("unknown", job_mode)

    # education (4.1%): the most common education FOR THAT JOB (management -> tertiary, ...).
    edu_by_job = bank[bank.education != "unknown"].groupby("job")["education"].agg(lambda s: s.mode()[0])
    mask = bank.education == "unknown"
    bank.loc[mask, "education"] = bank.loc[mask, "job"].map(edu_by_job)
    print("Most common education per job:", edu_by_job.to_dict())

    # contact (28.8%): KEEP "unknown" as its own category - too many to guess, and it carries a pattern.
    # poutcome (81.7%): not missing - it means "no previous campaign".
    bank["poutcome"] = bank["poutcome"].replace("unknown", "none")
    # pdays = -1 is not a real number of days: flag it, then use 999 = "never".
    bank["prev_contacted"] = (bank["pdays"] != -1).astype(int)
    bank["pdays"] = bank["pdays"].replace(-1, 999)

    print("'unknown' left:", (bank[CAT_COLS] == "unknown").sum()[lambda s: s > 0].to_dict())

    # ------------------------------------------------------------------ C5
    section("C5. Exploratory Data Analysis")
    bank["y_num"] = (bank["y"] == "yes").astype(int)          # 1 = subscribed, used for rates
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
    sns.histplot(data=bank, x="age", hue="y", bins=40, stat="density", common_norm=False, ax=ax[0],
                 palette=["#4C72B0", "#55A868"])
    ax[0].set(title="Age distribution by outcome")
    job_rate = bank.groupby("job")["y_num"].mean().sort_values() * 100
    job_rate.plot.barh(ax=ax[1], color="#8172B2", label="_nolegend_")
    ax[1].axvline(bank.y_num.mean() * 100, ls="--", color="k", lw=1, label="overall 11.7%")
    ax[1].set(title="Subscription rate by job", xlabel="% subscribed", ylabel=""); ax[1].legend()
    save_fig("bank_03_age_job")
    STATS["bank_rate_by_job"] = job_rate.round(1).to_dict()
    # INSIGHT: students (~29%) and retired (~23%) subscribe most, blue-collar least (~7%).

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
    m_rate = bank.groupby("month")["y_num"].mean().reindex(MONTHS) * 100
    m_cnt = bank["month"].value_counts().reindex(MONTHS)
    ax[0].bar(MONTHS, m_cnt, color="#CCCCCC"); ax[0].set_ylabel("Number of calls")
    a2 = ax[0].twinx(); a2.plot(MONTHS, m_rate, color="#C44E52", marker="o"); a2.set_ylabel("% subscribed")
    ax[0].set_title("Calls and subscription rate by month")
    p_rate = bank.groupby("poutcome")["y_num"].mean().sort_values() * 100
    p_rate.plot.bar(ax=ax[1], color=["#4C72B0", "#4C72B0", "#4C72B0", "#55A868"], rot=0)
    ax[1].set(title="Subscription rate by previous campaign outcome", ylabel="% subscribed", xlabel="")
    save_fig("bank_04_month_poutcome")
    STATS["bank_rate_by_month"] = m_rate.round(1).to_dict()
    STATS["bank_rate_by_poutcome"] = p_rate.round(1).to_dict()
    # INSIGHT: May has the most calls but a low rate; Mar/Sep/Oct/Dec are high.
    # A previous success -> about 65% subscribe again: the strongest signal.

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
    sns.boxplot(data=bank, x="y", y="duration", order=["no", "yes"], showfliers=False, ax=ax[0],
                palette=["#4C72B0", "#55A868"])
    ax[0].set(title="Call duration by outcome (seconds)")
    c_rate = bank.groupby("contact")["y_num"].mean() * 100
    c_rate.plot.bar(ax=ax[1], color="#DD8452", rot=0)
    ax[1].set(title="Subscription rate by contact type", ylabel="% subscribed", xlabel="")
    save_fig("bank_05_duration_contact")
    STATS["bank_duration_median"] = bank.groupby("y")["duration"].median().to_dict()
    STATS["bank_rate_by_contact"] = c_rate.round(1).to_dict()
    # LEAKAGE: duration is only known AFTER the call, when the outcome is already decided.
    # The UCI documentation says to discard it for a realistic model -> dropped in C7.

    # ------------------------------------------------------------------ C6
    section("C6. Outliers and normalization")
    bnum = ["age", "balance", "day", "duration", "campaign", "previous"]
    out_b = pd.DataFrame({"IQR outliers": {c: iqr_outliers(bank[c]) for c in bnum},
                          "min": bank[bnum].min(), "max": bank[bnum].max(),
                          "99th pct": bank[bnum].quantile(0.99).round(1)})
    print(out_b.to_string())
    STATS["bank_iqr_outliers"] = out_b["IQR outliers"].to_dict()

    # No rows deleted: extremes are mostly real, and deleting them would remove rare "yes" cases.
    # campaign (max 63) and previous (max 275) -> cap at the 99th percentile.
    for c in ["campaign", "previous"]:
        hi = np.ceil(bank[c].quantile(0.99))      # round up to a whole number of calls
        bank[c] = bank[c].clip(upper=hi)
        print(f"{c}: capped at {hi:.0f}")
    STATS["bank_caps"] = {"campaign": float(bank.campaign.max()), "previous": float(bank.previous.max())}

    # balance: very skewed with negative values (overdrafts). Box-Cox needs positive values,
    # so we use its extension Yeo-Johnson, which accepts zero and negatives.
    pt = PowerTransformer(method="yeo-johnson")
    bal_yj = pt.fit_transform(bank[["balance"]]).ravel()
    STATS["bank_balance_skew"] = {"raw": float(bank.balance.skew()), "yeo_johnson": float(pd.Series(bal_yj).skew())}
    print(f"balance skewness: raw {bank.balance.skew():.2f} -> Yeo-Johnson {pd.Series(bal_yj).skew():.2f}")

    fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
    sns.histplot(bank["balance"], bins=80, ax=ax[0], color="#C44E52"); ax[0].set(title="balance – original (€)", xlim=(-5000, 25000))
    sns.histplot(bal_yj, bins=120, ax=ax[1], color="#55A868"); ax[1].set(title="balance – Yeo-Johnson transformed", xlim=(-4, 4))
    save_fig("bank_06_balance_transform")
    bank["balance"] = bal_yj          # in Phase 2 the transformer is re-fitted on the training set

    # ------------------------------------------------------------------ C7
    section("C7. Encoding and feature selection")
    # binary yes/no -> 1/0; education has an order -> ordinal; the rest have no order -> one-hot.
    for c in ["default", "housing", "loan", "y"]:
        bank[c] = bank[c].map({"yes": 1, "no": 0})
    bank["education"] = bank["education"].map({"primary": 1, "secondary": 2, "tertiary": 3})

    bank_model = bank.drop(columns=["duration", "y_num"])        # duration = leakage
    # month is one-hot because its effect is not linear (Mar and Dec high, May low)
    bank_encoded = pd.get_dummies(bank_model, columns=["job", "marital", "contact", "poutcome", "month"],
                                  drop_first=True, dtype=int)
    print("Shape after encoding:", bank_encoded.shape)
    STATS["bank_final_shape"] = list(bank_encoded.shape)

    # Mutual information: any (also non-linear) dependency between a feature and y
    X = bank_encoded.drop(columns="y"); y = bank_encoded["y"]
    mi = pd.Series(mutual_info_classif(X, y, discrete_features="auto", random_state=42), index=X.columns).sort_values()
    STATS["bank_mi_top10"] = mi.sort_values(ascending=False).head(10).round(4).to_dict()
    print("Top 10 features by mutual information:\n" + mi.sort_values(ascending=False).head(10).round(4).to_string())
    plt.figure(figsize=(8, 8))
    mi.tail(20).plot.barh(color="#4C72B0")
    plt.title("Bank – top 20 features by mutual information with y"); plt.xlabel("mutual information")
    save_fig("bank_07_mutual_info")

    num_b = ["age", "balance", "day", "campaign", "pdays", "previous", "prev_contacted", "education", "housing", "loan", "y"]
    plt.figure(figsize=(8, 6.5))
    sns.heatmap(bank_encoded[num_b].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True, cbar_kws={"shrink": .7})
    plt.title("Bank – correlation heatmap (numeric & binary features)")
    save_fig("bank_08_heatmap")
    # pdays and prev_contacted: r = -0.99 (same history). No feature removed yet - Phase 2
    # decides with cross-validation.

    # ------------------------------------------------------------------ scaling
    section("C8. Scaling")
    # Standardization: needed for KNN (distances) and helps Logistic Regression.
    bank_scale_cols = ["age", "balance", "day", "campaign", "pdays", "previous"]
    bank_scaled = bank_encoded.copy()
    bank_scaled[bank_scale_cols] = StandardScaler().fit_transform(bank_scaled[bank_scale_cols])
    print("After standardization (mean, std):\n" +
          bank_scaled[bank_scale_cols].describe().loc[["mean", "std"]].round(2).to_string())

    bank_encoded.to_csv(OUT_DIR / "bank_clean.csv", index=False)
    print("Saved outputs/bank_clean.csv", bank_encoded.shape)
    return bank_encoded


if __name__ == "__main__":
    run()
