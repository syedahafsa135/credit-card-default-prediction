# Credit Card Default Prediction

**Compares three tuned models on 30,000 credit card clients and picks the one most likely to hold up on new clients.**

**Case study:** <https://syedahafsa135.github.io/projects/credit-default.html>

![ROC curves on the test set](outputs/fig_8_roc_curves.png)

## The problem

A bank wants to know which credit card clients will miss their next payment. Only 22.1% of clients default, so a model that always says "no default" is already 77.9% accurate. Accuracy alone is misleading, so I judged the models on ROC-AUC and on how many defaulters they catch (recall).

## Context

TC6444 mini project, Master of Data Science, Universiti Kebangsaan Malaysia (UKM).

## What I did

1. **Checked the data.** 30,000 clients of one Taiwanese bank, April to September 2005, 23 features. No missing values, but 35 duplicate rows (dropped, leaving 29,965) and some category codes the data dictionary doesn't list (moved into "others").
2. **Kept the outliers.** The IQR rule flags 8 to 10% of each bill and payment column. A large bill is a real client, not a typing error, so I kept them and reduced their effect with a power transform.
3. **Split first.** A 70/30 stratified split (20,975 / 8,990 clients) before any scaling, feature selection or tuning, so nothing about the test clients leaks into the models.
4. **Tuned three models.** Logistic Regression, Random Forest and Gradient Boosting, each with 5-fold cross-validation on ROC-AUC and balanced class weights. The number of features kept was tuned too.
5. **Chose on cross-validation.** I picked the final model on the cross-validation results, never on the test set, then checked the tuning by extending every search range one step.

![Default rate by most recent repayment status](outputs/fig_2_default_by_repayment_status.png)

*Repayment status separates the classes best: the default rate is 13 to 17% with no delay, 34% at one month late and 69% at two months late.*

## Key results

**Cross-validation (5-fold, training set)**

| Model | Train AUC | Validation AUC |
|---|---|---|
| Logistic Regression | 0.747 | 0.744 |
| Random Forest | 0.892 | 0.783 |
| Gradient Boosting | 0.805 | 0.783 |

**Test set (8,990 clients)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Always "no default" | 0.779 | 0 | 0 | 0 | 0.500 |
| Logistic Regression | 0.691 | 0.382 | 0.642 | 0.479 | 0.737 |
| Random Forest | 0.779 | 0.500 | 0.587 | 0.540 | 0.779 |
| **Gradient Boosting (final)** | 0.745 | 0.447 | **0.638** | 0.525 | **0.780** |

- **Gradient Boosting is the final model.** It ties Random Forest on AUC (0.780 against 0.779) but catches more defaulters (64% against 59%).
- **It overfits much less.** The gap between training and test AUC is 0.027 for Gradient Boosting and 0.114 for Random Forest.
- **Accuracy drops on purpose.** All three models score at or below the 77.9% baseline accuracy, because balanced class weights trade accuracy for catching defaulters.
- **What drives the predictions:** the most recent repayment status and the credit limit.

![Validation curve for tree depth](outputs/fig_5_validation_curve.png)

*Random Forest with simple settings: training AUC climbs to 1.00 as trees get deeper, while validation AUC peaks near depth 8 and then dips. This is why tuning matters.*

![Confusion matrices on the test set](outputs/fig_7_confusion_matrices.png)

## Tools

Python, pandas, scikit-learn, matplotlib, Google Colab.

## How to run it

Open [`credit_default_notebook.ipynb`](credit_default_notebook.ipynb) in Google Colab or Jupyter and run all cells. The notebook downloads the data from UCI with `ucimlrepo` and saves every table and figure to `outputs/`. The trained models (`.joblib`) are not in the repo; the notebook recreates them.

## Data

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), UCI Machine Learning Repository (Yeh and Lien), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). A copy with readable column names is in [`data/raw_data.csv`](data/raw_data.csv).

## Limitations

- The clients come from one Taiwanese bank in 2005.
- Some category codes are not documented by the data source.
- Using sex, age or marital status in credit decisions raises fairness questions.

## Folder structure

```
credit-card-default-prediction/
├── README.md
├── credit_default_notebook.ipynb
├── data/       raw_data.csv (30,000 clients)
└── outputs/    9 figures and 7 tables made by the notebook
```

---

Author: Syeda Hafsa · [Portfolio](https://syedahafsa135.github.io/) · [LinkedIn](https://www.linkedin.com/in/syeda-hafsa-140324224)
