# Customer Churn Prediction: who will leave, and is it worth calling them?

An end-to-end machine learning project for a telecom business: predict which customers are about to cancel, choose **who gets a retention offer based on expected money saved**, explain what drives churn, and score customers through a **Streamlit app** or a batch script.

![Savings vs threshold](images/savings_vs_threshold.png)

## Problem
About 1 in 4 customers in this data cancel. A retention offer can keep some of them, but every offer costs money. So the question is not only "who will churn?" but "**who is worth contacting?**". The project answers both.

## Data
[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) (`src/data.py` downloads it on first run).
- 7,043 customers, 19 columns: contract, services, billing, tenure, charges
- 26.5% churned
- 11 brand-new customers have a blank `TotalCharges`; they have paid nothing yet, so it is set to 0
- Stratified 80/20 train/test split (`random_state=42`)

## Approach
1. **Cleaning and features:** fix types, add `services_count` and `avg_monthly_spend`.
2. **Preprocessing in a `Pipeline`:** one-hot encoding for 16 categorical columns, scaling for numeric ones, so nothing leaks between folds.
3. **Model comparison** with 5-fold stratified cross-validation on the training set: Logistic Regression, Random Forest, Gradient Boosting, all with `class_weight="balanced"` for the imbalance.
4. **Business threshold:** instead of the default 0.5, pick the probability cut-off that gives the highest expected net savings on out-of-fold training predictions.
5. **Final evaluation** on the test set, used once.
6. **Explainability:** permutation importance on the original columns, so each driver is something a manager recognises.
7. **Serving:** `src/predict.py` scores a CSV; `app.py` is a Streamlit app for one customer or a whole file.

### Business assumptions
Kept in `src/business.py` so they are easy to change:
- a retention offer costs **$80** per contacted customer
- it keeps **30%** of the customers who were really leaving
- a kept customer is worth **12 months** of their monthly bill

## Results

Cross-validation (training set, 5 folds):

| Model | ROC-AUC | PR-AUC | Recall | Precision |
|---|---|---|---|---|
| **Logistic Regression** | **0.846** | **0.658** | 0.799 | 0.518 |
| Random Forest | 0.845 | 0.654 | 0.758 | 0.539 |
| Gradient Boosting | 0.839 | 0.651 | 0.762 | 0.538 |

Test set (1,409 customers, 374 churners), Logistic Regression: ROC-AUC **0.842**, PR-AUC **0.632** (no-skill baseline 0.265).

| Threshold | Accuracy | Precision | Recall | F1 | Customers contacted |
|---|---|---|---|---|---|
| 0.50 (default) | 0.738 | 0.504 | 0.783 | 0.614 | 581 |
| **0.60 (chosen for savings)** | **0.763** | **0.541** | 0.706 | 0.613 | **488** |

Net savings on the test set under the assumptions above:

| Strategy | Net savings |
|---|---|
| Contact nobody | $0 |
| Contact every customer | **−$14,746** (loses money) |
| Model, threshold 0.50 | $34,214 |
| **Model, threshold 0.60** | **$34,248**, with 93 fewer calls |

Sending offers to everyone loses money. Targeting with the model saves about **$34K per 1,409 customers** while contacting about a third of them.

![Churn by contract](images/churn_by_contract.png)

| Top drivers | Confusion matrix | Precision-recall |
|---|---|---|
| ![](images/top_features.png) | ![](images/confusion_matrix.png) | ![](images/pr_curve.png) |

**What drives churn:** tenure matters most (new customers leave), then monthly charges, internet type (fiber) and contract (month-to-month churns 43%, two-year 3%).

## Project structure
```
├── app.py                          # Streamlit app: one customer or a CSV upload
├── notebooks/customer_churn.ipynb  # the full story, with outputs
├── src/
│   ├── data.py       # download, clean, add features, split
│   ├── features.py   # ColumnTransformer: one-hot + scaling
│   ├── business.py   # savings model and threshold search
│   ├── train.py      # compare models, pick threshold, evaluate, explain, save
│   └── predict.py    # batch scoring CLI
├── tests/            # pipeline, savings maths and app tests
├── images/           # charts used in this README
├── results.json      # metrics written by train.py
└── requirements.txt
```

## How to run
```bash
git clone https://github.com/mostafanegm74/customer-churn-prediction.git
cd customer-churn-prediction
pip install -r requirements.txt

python -m src.train                                   # downloads data, trains, saves models/model.joblib and charts
python -m src.predict data/telco_churn.csv --out predictions.csv
pytest -q
streamlit run app.py                                  # then open http://localhost:8501
```

## Limits
- One public dataset from one company; real churn data would need its own checks.
- The savings figures depend on the assumed offer cost and success rate. Change them in `src/business.py` to match a real campaign.

## Tech
Python, scikit-learn, pandas, matplotlib, Streamlit, pytest

## Author
Mostafa Negm, AI & Machine Learning Engineer
