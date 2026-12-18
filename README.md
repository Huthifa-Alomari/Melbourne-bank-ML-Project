# Melbourne Housing & Bank Marketing – Machine Learning Project

Supervised machine learning on two real-world datasets, built in Python for the **Artificial Intelligence (CS362)** course at Jordan University of Science and Technology.

| Task | Dataset | Target | Type |
|---|---|---|---|
| 1 | [Melbourne Housing Market](https://www.kaggle.com/datasets/anthonypino/melbourne-housing-market) (34,857 rows, 21 columns) | `Price` | Regression |
| 2 | [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (45,211 rows, 17 columns) | `y`: did the client subscribe to a term deposit? | Binary classification |

**Status:** Phase 1 (data cleaning and EDA) is done. Phase 2 (model training and evaluation) is in progress.

**Tech:** Python, pandas, NumPy, scikit-learn, SciPy, Matplotlib, Seaborn, fuzzywuzzy

---

## Phase 1: data understanding, cleaning and EDA

### Melbourne Housing (regression)

- **Missing values:** up to 60% of some columns were empty (`BuildingArea` 60.6%, `YearBuilt` 55.4%). Dropping rows would have kept only 8,763 rows, so I filled gaps with **group medians** instead (for example, bathrooms by property type and room count) and kept **27,245 rows**.
- **Missing target:** removed 7,610 rows with no `Price`, because a model can't learn from them.
- **Dates:** parsed sale dates (Jan 2016 – Mar 2018) and checked them for errors.
- **Inconsistent text:** used fuzzy matching to merge spelling variants of suburbs and real-estate agents.
- **Impossible values:** fixed values such as a building area of 0 or a build year after the data was collected.
- **Outliers:** found them with the IQR rule and capped them instead of deleting rows.
- **Skewed target:** `Price` is strongly right-skewed (skew 2.59), so the model will use `log(Price)`.
- **Features:** one-hot encoding, Min-Max scaling and correlation analysis. Final shape: **27,245 × 29**.

### Bank Marketing (classification)

- **Hidden missing values:** the data uses `"unknown"` instead of empty cells (`poutcome` 81.7%, `contact` 28.8%). I treated each column differently, for example filling `education` with the most common value for the client's job.
- **Imbalanced target:** only **11.7%** of clients said "yes", which affects how Phase 2 models are trained and scored.
- **Skewed numbers:** reduced the skew of `balance` from 8.36 to 1.10 with a Yeo-Johnson transform.
- **Insights:** clients whose previous campaign succeeded said yes **64.7%** of the time, compared with 9.2% for new clients. The yes rate is about 52% in March but 6.7% in May.
- **Feature ranking:** mutual information to find the most useful features. Final shape: **45,211 × 40**.

### Sample charts

| Melbourne: price by property type and region | Bank: yes rate by month and previous outcome |
|---|---|
| ![Price by type and region](outputs/figures/mel_04_price_type_region.png) | ![Yes rate by month](outputs/figures/bank_04_month_poutcome.png) |

All 18 charts are in [`outputs/figures/`](outputs/figures/).

---

## Phase 2: models (in progress)

- Random Forest and XGBoost
- scikit-learn pipelines and cross-validation
- Checking for data leakage, underfitting and overfitting

## Project structure

```
Melbourne-bank-ML-Project/
├── main.py                           # runs Part A → B → C
├── src/
│   ├── utils.py                      # paths, settings, helper functions
│   ├── part_a_melbourne_cleaning.py  # Melbourne: understanding and cleaning
│   ├── part_b_melbourne_eda.py       # Melbourne: EDA, outliers, encoding, scaling
│   └── part_c_bank.py                # Bank Marketing: cleaning and EDA
├── data/raw/                         # original datasets (unchanged)
├── outputs/
│   ├── figures/                      # all charts
│   └── phase1_stats.json             # key numbers from Phase 1
├── requirements.txt
└── README.md
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

The program prints every step in the terminal and saves the charts, the cleaned CSV files and `phase1_stats.json` in `outputs/`. Each part can also run on its own, for example `python src/part_c_bank.py`.

## Data sources

- Melbourne Housing Market by Tony Pino, [Kaggle](https://www.kaggle.com/datasets/anthonypino/melbourne-housing-market)
- Bank Marketing by Moro, Rita and Cortez (2014), [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing)

## Author

**Huthifa Alomari** · [GitHub](https://github.com/Huthifa-Alomari) · [LinkedIn](https://www.linkedin.com/in/huthifa-alomari-088471330/)
