# Predicting Weekly Product Sales

## Project Overview
The goal of this project is to predict weekly unit sales for products across different stores by analyzing historical sales patterns, pricing strategies, and promotional activities. Accurate predictions help optimize inventory, pricing, and promotions, minimizing both stockouts and overstock situations.

## Problem Statement
Develop a demand prediction model that forecasts units sold by analyzing historical sales data, pricing strategies, and promotional activities. This helps businesses maximize revenue while minimizing lost sales.

## Dataset
- Total records: 150,150  
- Features (initial 9 columns):
  1. `record_ID` – unique row number (dropped for modeling)  
  2. `week` – week start date  
  3. `store_id` – store number  
  4. `sku_id` – product code  
  5. `total_price` – actual selling price  
  6. `base_price` – original price before discounts  
  7. `is_featured_sku` – featured in promotions (0/1)  
  8. `is_display_sku` – displayed in-store (0/1)  
  9. `units_sold` – target variable  
- Target variable: `units_sold`  

## Exploratory Data Analysis (EDA)
- Seasonality:  
  - Peaks: May, January  
  - Lowest: November–December  
  - Yearly trend: 2012 highest engagement, slight decline in 2013  
- Feature correlation with demand:  
  - `is_display_sku` (0.36) and `is_featured_sku` (0.34) – promotions and displays increase sales  
  - Price negatively correlated (`base_price`: -0.14, `total_price`: -0.23) – higher prices reduce demand  
  - Calendar variables (`month`, `day`, `year`) have minimal direct correlation  
- Target distribution: Right-skewed, mean = 52, median = 35, extreme outliers >2800 units  

## Data Preprocessing
1. Dropped irrelevant column: `record_ID`  
2. Filtered outliers in `units_sold` using the 99th percentile  
3. One-hot encoded categorical features: `store_id` → `store_*`, `sku_id` → `item_*`  
4. Extracted `day`, `month`, `year` from `week` column  
5. Split dataset into training and testing sets:  

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) 

## Baseline Model

**Algorithm: Random Forest Regressor (default hyperparameters)**

Performance metrics:

`R²: 0.778`

`MAE: 13.85`

`MSE: 729.28`

`RMSE: 27.01`

## Improved Model

**Enhancements:**

Outlier handling (99th percentile filtering)

One-hot encoding for categorical features

Performance after preprocessing:


`R²: 0.826`

`MAE: 11.30`

`MSE: 317.80`

`RMSE: 17.83`



Hyperparameter Tuning

Algorithm: Random Forest Regressor

Parameter grid used:
```
param_grid = {
    'n_estimators':[100,125,150],
    'min_samples_split':[2,3]
}
```

## Hyperparameter Tuning

- Cross-validation: 3-fold (cv=3)  
- Parallelization: n_jobs=-1  
- Best parameters found:
```  
{'n_estimators': 150, 'min_samples_split': 3}
```

## Performance after tuning
- `R²: 0.827  `
- `MAE: 11.25`  
- `MSE: 315.72  `
- `RMSE: 17.77  `

## Evaluation Metrics
- **R² (Coefficient of Determination):** Measures how well the model explains variance in the target  
- **MAE (Mean Absolute Error):** Average prediction error in units  
- **MSE (Mean Squared Error):** Penalizes larger errors more  
- **RMSE (Root Mean Squared Error):** Standard deviation of prediction errors  

## Libraries Used
- Python 3.x  
- pandas, numpy  
- scikit-learn (RandomForestRegressor, GridSearchCV)  
- matplotlib, seaborn (for visualization)  

## Author
- Name: Mrigendra Pratap Singh  
- Email: 488mrigendrapratap@gmail.com  
