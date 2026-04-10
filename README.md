# Customer Churn Prediction

**Business question:** Which customers are likely to cancel — and what can we do before they leave?

## Dataset
[Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
7,043 customers, 21 features including contract type, tenure, monthly charges, and service usage.

## Key Insights

- **Best model:** XGBoost — ROC AUC 0.839, 80% recall on churners (correctly flags 4 out of 5 customers who will leave)
- **Contract type is the #1 driver:** Month-to-month customers churn at 42.7% vs. just 2.8% for two-year contracts — the single highest-leverage retention lever
- **New customers are the highest risk:** 47.7% of customers churn within their first 12 months, dropping to 9.5% after 4 years — onboarding is critical
- **Fiber optic has a problem:** 41.9% churn rate vs. 19% for DSL — a pricing or service quality issue that needs investigation before further growth investment
- **Electronic check is a churn signal:** Customers paying by electronic check churn at significantly higher rates than those on auto-pay methods

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Open the analysis notebook
jupyter notebook notebooks/churn_analysis.ipynb
```

## Model Results

| Model | ROC AUC | Churn Recall | Churn Precision |
|-------|---------|--------------|----------------|
| Logistic Regression | 0.835 | 0.80 | 0.49 |
| Random Forest | 0.822 | 0.48 | 0.63 |
| **XGBoost** | **0.839** | **0.80** | **0.49** |

## Skills Demonstrated
- Binary classification with **Scikit-learn** and **XGBoost**
- Class imbalance handling via `class_weight='balanced'` and `scale_pos_weight`
- Business-driven model evaluation (recall over accuracy)
- Feature importance with **SHAP** values
- Translating model output into prioritized business recommendations
