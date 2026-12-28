# Credit card default prediction: classical ML with cost-based thresholds

Are tree-based models (Random Forest, LightGBM) really better than logistic regression for predicting credit card default, and which decision threshold should a bank use when missing a defaulter costs more than wrongly flagging a good client?

> **Status:** work in progress.

## Key results

*To be added after the final evaluation on the test set.*

| Model | ROC-AUC (CV, mean ± std) | PR-AUC (CV, mean ± std) |
| --- | --- | --- |
| Dummy (most frequent class) | | |
| Logistic regression | | |
| Random Forest | | |
| LightGBM | | |

## Data

- **Dataset:** [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (UCI Machine Learning Repository), Yeh, I. C. and Lien, C. H. (2009).
- **Size:** 30,000 credit card clients in Taiwan (April–September 2005), 23 features.
- **Target:** default payment in the next month (yes / no); about 22% of clients default, so the classes are imbalanced.
- **Features:** credit limit, demographics (sex, education, marital status, age), repayment status for the last 6 months (`PAY_0`–`PAY_6`), bill amounts and payment amounts for the last 6 months.
- The data is loaded with the `ucimlrepo` package; nothing is stored in this repository.

## Approach

1. **Exploratory data analysis** (`01_eda.ipynb`): target balance, feature types, undocumented category values, repayment history, possible data leakage.
2. **Baseline** (`02_baseline.ipynb`): stratified train/test split; dummy classifier and logistic regression in a scikit-learn `Pipeline` (scaling and one-hot encoding inside the pipeline to avoid leakage); 5-fold stratified cross-validation.
3. **Tree-based models** (`03_tree_models.ipynb`): Random Forest and LightGBM with the same cross-validation, simple tuning, comparison with the baseline.
4. **Threshold and interpretation** (`04_threshold_and_interpretation.ipynb`): cost-based decision threshold, probability calibration, permutation importance, one final evaluation on the test set.

**Metrics:** ROC-AUC and PR-AUC (more informative for imbalanced classes), precision and recall at the chosen threshold, and the expected cost of errors. Accuracy is reported only for reference, because a model that predicts "no default" for everyone already reaches about 78%.

## Findings

*To be added.*

## Limitations

*To be added.*

## Project structure

```
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline.ipynb
│   ├── 03_tree_models.ipynb
│   └── 04_threshold_and_interpretation.ipynb
├── requirements.txt
└── README.md
```

## How to run

1. Create and activate a virtual environment, then install the packages:
   ```
   python -m venv .venv
   .venv\Scripts\activate          # on macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Run the notebooks in order, from `01_eda.ipynb` to `04_threshold_and_interpretation.ipynb`. The data is downloaded automatically by `ucimlrepo`.

## Tools

Python, pandas, scikit-learn, LightGBM, matplotlib, Jupyter, Git.
