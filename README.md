# House Price Prediction (PRCP-1020)

## Project Overview

This project develops a robust machine learning model to predict residential house sale prices based on a comprehensive set of property features. It is a **regression** problem focused on accurate price prediction, feature impact analysis, and actionable business recommendations.

**Goal:**
- Accurate prediction of `SalePrice`
- Deep understanding of feature importance
- Business insights for real estate decision-making

The final model achieves strong performance (**Tuned XGBoost R² ≈ 0.8745**) after extensive data cleaning, exploratory analysis, feature engineering, model comparison, and hyperparameter tuning.

---

## Dataset

- **Source**: PRCP-1020 House Price Prediction dataset (Ames Housing style data)
- **Shape**: 1,460 rows × 81 columns
- **Target Variable**: `SalePrice` (continuous)
- **Features**: Mix of numerical and categorical variables describing:
  - Lot characteristics (size, frontage, shape, configuration)
  - Building attributes (quality, condition, style, year built/remodeled)
  - Basement, garage, and exterior features
  - Amenities (fireplaces, pool, porch areas, etc.)
  - Neighborhood and location-related attributes
  - Sale details (type, condition, month/year sold)

**Key Challenges in the Data:**
- Significant missing values (especially in features like Alley, PoolQC, Fence, MiscFeature, FireplaceQu, LotFrontage, Garage-related columns)
- Mix of ordinal and nominal categorical variables
- Right-skewed target variable (`SalePrice`)
- High dimensionality and potential multicollinearity

---

## Project Pipeline

The end-to-end workflow follows a structured data science process:

1. **Load Data** – Download and unzip the dataset; load into pandas DataFrame
2. **Understand Data** – Shape, data types, basic statistics, missing value analysis
3. **Data Cleaning** – Domain-aware handling of missing values (e.g., “None” for absent features, median/mode imputation where appropriate)
4. **Exploratory Data Analysis (EDA)** – Distribution analysis, correlation studies, categorical vs. target relationships, outlier detection
5. **Feature Engineering** (Critical Phase) – Creation of high-impact derived features
6. **Encoding + Scaling** – One-hot encoding for categoricals; scaling for distance-based models
7. **Train/Test Split** – Proper separation with stratification considerations where relevant
8. **Model Training** – Multiple algorithms evaluated
9. **Evaluation & Comparison** – R², RMSE, and other regression metrics
10. **Hyperparameter Tuning** – GridSearchCV on top-performing models
11. **Final Model Selection** – Best performing model chosen
12. **Model Persistence** – Saved as `final_best_model.pkl` for deployment
13. **Business Insights & Recommendations**

---

## Critical Insight: Feature Engineering

This dataset contains 79 features with complex interactions. **Skipping feature engineering leads to average performance.** Proper engineering can improve R² by 5–10% or more.

### High-Impact Engineered Features (Recommended / Used)

```python
df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']
df['TotalBathrooms'] = df['FullBath'] + 0.5 * df['HalfBath'] + df['BsmtFullBath'] + 0.5 * df['BsmtHalfBath']
df['HouseAge'] = df['YrSold'] - df['YearBuilt']
df['RemodAge'] = df['YrSold'] - df['YearRemodAdd']
df['TotalPorchSF'] = (df['OpenPorchSF'] + df['EnclosedPorch'] + 
                      df['3SsnPorch'] + df['ScreenPorch'])
```

Additional beneficial transformations:
- Log-transform the target: `df['SalePrice'] = np.log1p(df['SalePrice'])` (highly recommended due to skewness)
- Interaction features and quality/condition combinations
- Binary indicators for presence of pool, fireplace, garage, etc.

---

## Models Evaluated

| Model                        | Type                  | Notes                                      |
|-----------------------------|-----------------------|--------------------------------------------|
| Linear Regression           | Linear                | Baseline                                   |
| Ridge / Lasso               | Regularized Linear    | Handles multicollinearity                  |
| Decision Tree               | Tree-based            | Interpretable but prone to overfitting     |
| Random Forest               | Ensemble (Bagging)    | Strong baseline ensemble                   |
| Gradient Boosting           | Ensemble (Boosting)   | High performance                           |
| XGBoost                     | Advanced Boosting     | **Best overall performer**                 |
| SVR                         | Kernel-based          | Computationally heavier                    |
| K-Nearest Neighbors         | Instance-based        | Sensitive to scaling and dimensionality    |

### Hyperparameter Tuning (GridSearchCV)

- **XGBoost**: `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`
- **Random Forest**: `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`
- **Gradient Boosting**: `n_estimators`, `learning_rate`, `max_depth`, `subsample`

---

## Final Results (After Tuning)

| Model                  | R² Score   | RMSE (log scale) |
|------------------------|------------|------------------|
| **XGBoost (Tuned)**    | **0.8745** | **0.1405**       |
| Gradient Boosting      | 0.8702     | 0.1430           |
| Random Forest          | 0.8476     | 0.1549           |

**Selected Final Model**: Tuned **XGBoost**  
**Saved Artifact**: `final_best_model.pkl`

---

## Key Insights from the Analysis

- **OverallQual** (Overall material and finish quality) has the strongest positive impact on sale price.
- **Total living area** (GrLivArea / engineered TotalSF) is a major driver of value.
- **Newer houses** and recently remodeled properties command higher prices (HouseAge and RemodAge are important).
- **Neighborhood** is a highly significant categorical factor — location strongly influences pricing.
- Presence and quality of basement, garage, and exterior features contribute meaningfully.
- Amenities such as fireplaces and high-quality kitchens also add value.

---

## Business Recommendations

1. **Prioritize Overall Quality Improvements** – Upgrading materials and finishes yields the highest return on investment.
2. **Maximize Usable Living Space** – Larger total square footage (including well-finished basements) significantly increases property value.
3. **Strategic Renovation** – Targeted remodeling (especially kitchens, bathrooms, and exteriors) improves resale value.
4. **Location Matters** – Neighborhood characteristics should be a core consideration in pricing strategy and investment decisions.
5. **Data-Driven Pricing** – Use the trained model as a decision-support tool for appraisals, pricing recommendations, and investment analysis.

---

## Challenges Faced & Solutions

| Challenge                     | Solution Applied                                      |
|-------------------------------|-------------------------------------------------------|
| Extensive missing values      | Domain-based imputation (“None”, median, mode)        |
| High cardinality categoricals | One-hot encoding + careful feature selection          |
| Right-skewed target           | Log1p transformation of SalePrice                     |
| Overfitting in tree models    | Cross-validation + systematic hyperparameter tuning   |
| Complex feature interactions  | Explicit feature engineering + ensemble methods       |

---

## How to Reproduce

### Requirements
```bash
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
joblib
```

### Steps
1. Clone or download the project files.
2. Open the Jupyter notebook `PRCP_1020_HousePricePred.ipynb`.
3. Ensure the dataset is available (or re-download via the provided URL in the notebook).
4. Run cells sequentially.
5. The best model will be saved as `final_best_model.pkl`.

### Loading the Saved Model
```python
import joblib
model = joblib.load("final_best_model.pkl")
predictions = model.predict(X_new)
```

---

## Project Structure (Typical)

```
├── PRCP_1020_HousePricePred.ipynb   # Main analysis notebook
├── final_best_model.pkl             # Trained XGBoost model
├── Data/
│   ├── data.csv                     # Raw dataset
│   └── house prices.docx            # Documentation
└── README.md                        # This file
```

---

## Conclusion

This project demonstrates a complete, production-oriented machine learning workflow for house price prediction. Through careful data cleaning, domain-informed feature engineering, rigorous model comparison, and hyperparameter optimization, a high-performing XGBoost model was developed.

The resulting model not only delivers strong predictive accuracy but also yields interpretable insights that can support real-world pricing and investment decisions in the residential real estate domain.

---

**Author / Project**: PRCP-1020 House Price Prediction Capstone  
**Framework**: Scikit-learn + XGBoost  
**Last Updated**: Based on the provided notebook analysis
