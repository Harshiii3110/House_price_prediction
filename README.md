 <div align="center">

# House Price Prediction

### An End-to-End Machine Learning Approach to Residential Property Price Estimation

<p>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white" alt="Pandas">
  <img src="https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/Matplotlib-Visualization-11557C" alt="Matplotlib">
  <img src="https://img.shields.io/badge/Seaborn-Statistical%20Plots-4C72B0" alt="Seaborn">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/Project-Completed-2E8B57" alt="Project Completed">
</p>

**Predicting residential property prices using supervised machine learning**

</div>

---

## Project Overview

How accurately can the selling price of a residential property be predicted using its physical characteristics, quality, and geographical location?

This project develops an end-to-end Machine Learning regression system to estimate residential house prices using the **King County House Sales dataset**.

The project covers the complete Machine Learning lifecycle, beginning with dataset inspection and exploratory data analysis, followed by data preparation, feature engineering, preprocessing, model development, cross-validation, hyperparameter tuning, and final model evaluation.

Multiple regression algorithms are implemented and compared against a simple baseline model. A tuned Random Forest Regressor is selected based on its cross-validation performance.

The final model achieves an **R² score of 0.8237** on the held-out test dataset, with a Mean Absolute Error of approximately USD 94,520.

## At a Glance

| Project Attribute | Details |
|---|---|
| Project | House Price Prediction |
| Domain | Machine Learning |
| Problem Type | Supervised Learning — Regression |
| Dataset | King County House Sales |
| Original Records | 21,613 |
| Original Features | 21 |
| Target Variable | `price` |
| Training Data | 17,290 records |
| Testing Data | 4,323 records |
| Models Evaluated | 5 |
| Cross-Validation | 5-Fold |
| Final Model | Tuned Random Forest Regressor |
| Test R² Score | **0.8237** |
| Test MAE | **USD 94,520.46** |
| Test RMSE | **USD 163,236.45** |
| Exported Visualizations | 7 |
| Programming Language | Python |

## Table of Contents

1. [Project Objectives](#project-objectives)
2. [Dataset Description](#dataset-description)
3. [Technologies and Libraries](#technologies-and-libraries)
4. [Machine Learning Workflow](#machine-learning-workflow)
5. [Data Preparation and Quality Assessment](#data-preparation-and-quality-assessment)
6. [Exploratory Data Analysis](#exploratory-data-analysis)
7. [Feature Engineering](#feature-engineering)
8. [Data Preprocessing](#data-preprocessing)
9. [Model Development](#model-development)
10. [Cross-Validation](#cross-validation)
11. [Hyperparameter Tuning](#hyperparameter-tuning)
12. [Model Evaluation and Performance](#model-evaluation-and-performance)
13. [Feature Importance and Explainability](#feature-importance-and-explainability)
14. [Error Analysis and Failure Cases](#error-analysis-and-failure-cases)
15. [Prediction System and Model Saving](#prediction-system-and-model-saving)
16. [Limitations and Assumptions](#limitations-and-assumptions)
17. [Repository Structure](#repository-structure)
18. [Installation and Execution](#installation-and-execution)
19. [Future Improvements](#future-improvements)
20. [Conclusion](#conclusion)

---

## Project Objectives

The primary objective is to develop a regression model that predicts residential house prices from available property features.

The specific objectives are:

- Inspect the dataset and understand its structure and distributions.
- Check data quality and identify unusual observations.
- Perform exploratory data analysis to discover patterns and relationships.
- Handle missing values and prepare numerical and categorical features.
- Perform feature engineering to derive meaningful property attributes.
- Apply feature scaling and categorical encoding.
- Implement train-test splitting and cross-validation.
- Develop and compare multiple regression algorithms.
- Establish a simple baseline for performance comparison.
- Tune model hyperparameters to improve predictive performance.
- Evaluate models using MAE, RMSE and R².
- Analyze feature importance and prediction errors.
- Save a reusable prediction pipeline.

## Dataset Description

This project uses the **King County House Sales dataset**, which contains residential property sale information from King County, Washington, USA.

The dataset includes property characteristics such as the number of bedrooms and bathrooms, living area, lot size, construction quality, condition, geographical coordinates, and sale price.

### Dataset Information

| Attribute | Description |
|---|---|
| Dataset Name | King County House Sales |
| File Name | `kc_house_data.csv` |
| Original Records | 21,613 |
| Original Columns | 21 |
| Target Variable | `price` |
| Data Period | May 2014 – May 2015 |
| Geographical Coverage | King County, Washington, USA |
| Problem Type | Regression |

### Important Features

| Feature | Description |
|---|---|
| `price` | Sale price of the property |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |
| `sqft_living` | Interior living area in square feet |
| `sqft_lot` | Lot area in square feet |
| `floors` | Number of floors |
| `waterfront` | Indicates whether the property has waterfront access |
| `view` | View quality rating |
| `condition` | Overall condition rating |
| `grade` | Construction and design quality rating |
| `sqft_above` | Above-ground living area |
| `sqft_basement` | Basement area |
| `yr_built` | Construction year |
| `yr_renovated` | Renovation year |
| `zipcode` | Property ZIP code |
| `lat` | Latitude |
| `long` | Longitude |
| `sqft_living15` | Average living area of nearby properties |
| `sqft_lot15` | Average lot area of nearby properties |

The target variable for the regression problem is `price`.

**Dataset source:** [King County House Sales dataset – Kaggle](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction)

The CSV file is not included in this repository. Download the dataset and upload it to the notebook environment using the filename `kc_house_data.csv`.

---

## Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Numerical computations |
| Pandas | Data manipulation and analysis |
| Matplotlib | Chart creation |
| Seaborn | Statistical visualization |
| Scikit-learn | Preprocessing, model training and evaluation |
| SciPy | Scientific computing |
| Joblib | Model serialization and loading |
| Google Colab | Notebook development and execution |
| GitHub | Version control and project hosting |

---

## Machine Learning Workflow

The project follows a structured Machine Learning workflow:

```text
Dataset Loading
       |
       v
Data Understanding and Profiling
       |
       v
Data Quality Assessment
       |
       v
Exploratory Data Analysis
       |
       v
Feature Engineering
       |
       v
Train-Test Split
       |
       v
Preprocessing Pipeline
       |
       v
Baseline and Regression Models
       |
       v
Cross-Validation
       |
       v
Hyperparameter Tuning
       |
       v
Final Model Selection
       |
       v
Test Dataset Evaluation
       |
       v
Feature Importance and Error Analysis
       |
       v
Model Saving and Prediction
```

## Data Preparation and Quality Assessment

The initial dataset was inspected to understand its dimensions, feature types, distributions, and data quality.

### Initial Dataset Assessment

- Original dataset shape: **21,613 rows × 21 columns**.
- Missing values: No missing values detected during the initial assessment.
- Duplicate records: No duplicate rows identified.
- Data types and unique values were examined.
- Numerical and categorical features were identified.
- Unusual observations and potentially invalid property values were investigated.

### Data Quality Investigations

The following checks were performed:

1. Missing-value assessment.
2. Duplicate-record verification.
3. Unique-value analysis.
4. Validation of property attributes.
5. Examination of unusual bedroom and bathroom values.
6. Investigation of extreme property records.
7. Inspection of renovation-year values.

The `yr_renovated` value of zero was interpreted as indicating that a property had not been renovated.

Extreme values were investigated rather than automatically removed, since some unusually large or expensive properties may represent legitimate houses.

### Data Preparation Considerations

Feature engineering introduced a small number of missing values in derived features, such as house age and living area per bedroom. These were handled through the preprocessing pipeline rather than fitting imputers on the complete dataset.

---

## Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the distribution of house prices and identify relationships between property characteristics and the target variable.

The analysis covered:

- Univariate numerical analysis.
- Categorical feature analysis.
- Target variable distribution.
- Bivariate and multivariate relationships.
- Correlation analysis.
- Outlier investigation.
- Geographical patterns.
- Temporal patterns.

### EDA Investigations

The notebook includes:

1. Numerical feature distributions.
2. House price distribution and skewness.
3. Categorical feature distributions.
4. Bedroom, bathroom and floor analysis.
5. Waterfront, view, condition and grade comparisons.
6. Correlation analysis between numerical variables.
7. Bivariate relationships between property features and price.
8. Multivariate analysis.
9. Geographical patterns using latitude and longitude.
10. Temporal patterns in property sale dates.
11. Outlier investigation using statistical methods.
12. Multicollinearity analysis using Variance Inflation Factor (VIF).

### Correlation and Multicollinearity

A correlation matrix was generated to examine linear relationships between numerical features.

The analysis also investigated multicollinearity among living-area features. In particular, `sqft_living` is exactly related to the sum of `sqft_above` and `sqft_basement`, which required careful consideration during VIF analysis.

Correlation indicates association, not causation.

---

## Feature Engineering

Feature engineering was performed to derive additional information from the original housing attributes.

| Engineered Feature | Description |
|---|---|
| `house_age` | Approximate age of the property at the time of sale |
| `was_renovated` | Indicates whether the property was renovated |
| `years_since_renovation` | Time elapsed since renovation |
| `lot_to_living_ratio` | Ratio of lot area to living area |
| `basement_percentage` | Basement area as a percentage of living area |
| `living_area_per_bedroom` | Living area divided by the number of bedrooms |
| `sale_month` | Month of property sale |
| `zipcode_region` | ZIP-code-based geographical feature |

These features were created to represent property age, renovation status, area relationships, and geographical information.

### Feature Selection

The target variable `price` was separated from the input features.

Identifiers and unsuitable raw fields were excluded from model inputs.

The final modeling dataset contained:

- **21 input features**
- **1 target variable**
- **21,613 original observations**

The feature selection process was designed to avoid including the target variable or information derived from the target in the input matrix.

---

## Data Preprocessing

The dataset contained numerical, binary, ordinal, and categorical features. Different preprocessing strategies were applied according to feature type.

### Train-Test Split

The dataset was divided into training and testing subsets using an 80:20 split.

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 17,290 | 80% |
| Testing | 4,323 | 20% |
| Total | 21,613 | 100% |

The split was performed before fitting preprocessing transformations.

### Preprocessing Strategies

| Feature Group | Preprocessing |
|---|---|
| Numerical | Median imputation and StandardScaler |
| Binary | Most-frequent imputation |
| Ordinal | Most-frequent imputation and StandardScaler |
| Categorical | Most-frequent imputation and OneHotEncoder |

A `ColumnTransformer` was used to combine the transformations.

### Preventing Data Leakage

To ensure a reliable evaluation:

- The training and testing datasets were separated before fitting preprocessing transformations.
- Imputers, scalers, and encoders were fitted using training data only.
- Scikit-learn pipelines combined preprocessing with model training.
- Cross-validation was performed on the original training features using complete pipelines.
- The held-out test dataset was reserved for final evaluation.

The preprocessing pipeline transformed the training and test data into 90 model input columns after encoding.

---

## Model Development

Five regression models were implemented and compared.

### 1. Dummy Regressor — Baseline

A `DummyRegressor` using the mean strategy was implemented as the baseline model.

It predicts the average target value and provides a simple reference point for evaluating whether the trained models learn useful patterns.

### 2. Linear Regression

Linear Regression was implemented as a fundamental regression algorithm to model linear relationships between the input features and house prices.

### 3. Ridge Regression

Ridge Regression extends linear regression by introducing L2 regularization to reduce the impact of large coefficients.

### 4. Decision Tree Regressor

A Decision Tree Regressor was used to capture nonlinear relationships and interactions between property characteristics.

### 5. Random Forest Regressor

Random Forest combines multiple decision trees to improve prediction stability and capture complex patterns in the housing data.

---

## Cross-Validation

Five-fold cross-validation was performed on the training dataset to assess model generalization.

The training data was divided into five folds. Each fold was used for validation once while the remaining folds were used for training.

### Initial Cross-Validation Results

| Model | Mean MAE (USD) | Mean RMSE (USD) | Mean R² |
|---|---:|---:|---:|
| Linear Regression | 94,236.79 | 158,468.12 | 0.81 |
| Ridge Regression | 94,252.39 | 158,475.29 | 0.81 |
| Random Forest | 93,080.10 | 167,060.71 | 0.79 |
| Decision Tree | 101,968.46 | 187,599.21 | 0.73 |
| Dummy Regressor | 231,698.51 | 360,733.79 | -0.00 |

The results provide a more reliable comparison than relying on a single train-test split.

---

## Hyperparameter Tuning

Hyperparameter tuning was performed to improve model performance.

### Ridge Regression

GridSearchCV was used to evaluate different regularization strengths.

Tested alpha values:

`[0.01, 0.1, 1, 10, 100]`

Best alpha: **0.01**

Best cross-validation RMSE: **USD 158,468.56**

### Decision Tree Regressor

GridSearchCV was used to investigate different tree depths and minimum sample requirements.

Best parameters:

| Parameter | Selected Value |
|---|---:|
| `max_depth` | 10 |
| `min_samples_split` | 10 |
| `min_samples_leaf` | 2 |

Best cross-validation RMSE: **USD 167,199.45**

### Random Forest Regressor

RandomizedSearchCV was used to explore a smaller hyperparameter search space due to computational constraints.

Best parameters:

| Parameter | Selected Value |
|---|---|
| `n_estimators` | 30 |
| `max_depth` | 12 |
| `min_samples_split` | 5 |
| `min_samples_leaf` | 2 |
| `max_features` | `sqrt` |
| `random_state` | 42 |

Best three-fold tuning RMSE: **USD 159,764.51**

The selected Random Forest configuration was subsequently evaluated using the same five-fold cross-validation procedure as the other tuned models.

---

## Model Evaluation and Performance

The final models were evaluated using three regression metrics.

### Evaluation Metrics

**Mean Absolute Error (MAE)**

Measures the average absolute difference between actual and predicted house prices. Lower values indicate smaller average prediction errors.

**Root Mean Squared Error (RMSE)**

Measures prediction error while penalizing larger errors more strongly. Lower values indicate better predictive performance.

**R² Score**

Measures the proportion of variance in the target variable explained by the regression model. Higher values generally indicate better explanatory performance.

### Initial Model Comparison

| Model | MAE (USD) | RMSE (USD) | R² |
|---|---:|---:|---:|
| Linear Regression | 97,600.85 | 168,401.89 | 0.8124 |
| Ridge Regression | 97,627.59 | 168,503.54 | 0.8122 |
| Random Forest | 98,136.86 | 174,383.86 | 0.7988 |
| Decision Tree | 104,655.12 | 209,948.71 | 0.7084 |
| Dummy Regressor | 239,998.84 | 388,987.48 | -0.0009 |

The trained regression models substantially outperform the mean baseline.

### Tuned Model Comparison

All tuned models were evaluated using five-fold cross-validation.

| Model | Mean MAE (USD) | Mean RMSE (USD) | Mean R² |
|---|---:|---:|---:|
| Random Forest | **89,002.07** | **155,502.01** | **0.81** |
| Linear Regression | 94,236.79 | 158,468.12 | 0.81 |
| Ridge Regression | 94,253.74 | 158,468.56 | 0.81 |
| Decision Tree | 91,851.07 | 167,199.45 | 0.78 |

The tuned Random Forest achieved the lowest mean MAE and RMSE among the evaluated tuned models.

### Final Test Dataset Results

The selected Random Forest model was evaluated on the held-out test dataset.

| Metric | Final Test Result |
|---|---:|
| MAE | **USD 94,520.46** |
| RMSE | **USD 163,236.45** |
| R² | **0.8237** |

The final test R² indicates that the model explains approximately **82.37% of the variation** in house prices in the held-out test dataset.

### Actual vs Predicted Prices

![Actual vs Predicted Prices](visualizations/model_evaluation/actual_vs_predicted.png)

The scatter plot compares actual house prices with the predictions generated by the final model.

Points closer to the diagonal reference line indicate more accurate predictions. Many predictions are reasonably close to their actual values, while some expensive properties have larger deviations.

### Model Comparison by RMSE

![Model Comparison RMSE](visualizations/model_evaluation/model_comparison_rmse.png)

This visualization compares model RMSE values and helps identify the models with lower prediction errors.

---

## Feature Importance and Explainability

Feature importance analysis was performed to understand which property characteristics contributed most to the Random Forest model's predictions.

Two approaches were used.

### 1. Impurity-Based Feature Importance

The Random Forest model's built-in `feature_importances_` attribute was used to calculate impurity-based feature importance.

![Impurity Feature Importance](visualizations/feature_importance/impurity_feature_importance.png)

The leading features included:

| Feature | Approximate Importance |
|---|---:|
| `sqft_living` | 0.20 |
| `grade` | 0.14 |
| `lat` | 0.09 |
| `living_area_per_bedroom` | 0.09 |
| `sqft_living15` | 0.08 |
| `bathrooms` | 0.07 |
| `view` | 0.05 |

### 2. Permutation Feature Importance

Permutation importance measures how much model performance changes when an individual feature is shuffled.

![Permutation Feature Importance](visualizations/feature_importance/permutation_feature_importance.png)

Leading features based on permutation importance included:

| Feature | Importance |
|---|---:|
| `sqft_living` | 54,204.81 |
| `lat` | 47,462.85 |
| `grade` | 42,042.39 |
| `zipcode_region` | 21,191.20 |
| `sqft_living15` | 19,586.68 |
| `long` | 16,568.38 |
| `living_area_per_bedroom` | 14,234.19 |

### Key Observations

- Living area is one of the most influential predictors.
- Construction and design quality represented by `grade` contributes substantially.
- Geographical information, including latitude, longitude and ZIP-code region, plays an important role.
- Nearby property characteristics also provide useful information.
- Both importance techniques identify property size, quality and location as important predictive factors.

Feature importance describes predictive contribution and should not be interpreted as proof of causation. Correlated features can also influence importance estimates.

---

## Error Analysis and Failure Cases

Error analysis was conducted to understand where the model performs well and where its predictions become less reliable.

### 1. Residual Distribution

![Residual Distribution](visualizations/model_evaluation/residual_distribution.png)

Residuals were calculated as actual price minus predicted price.

The residual distribution is concentrated around zero but has long tails, indicating that a smaller number of properties have substantially larger prediction errors.

### 2. Residuals vs Predicted Prices

![Residuals vs Predicted](visualizations/model_evaluation/residuals_vs_predicted.png)

The residual plot helps identify patterns in prediction errors.

The spread of errors increases at higher predicted prices, suggesting possible heteroscedasticity. This indicates that prediction uncertainty may be greater for expensive properties.

### 3. Prediction Error Across Price Groups

![Error by Price Group](visualizations/model_evaluation/error_by_price_group.png)

The model was also evaluated across four price groups.

| Price Group | Records | MAE (USD) | RMSE (USD) |
|---|---:|---:|---:|
| Low Price | 1,085 | 68,839.19 | 84,460.00 |
| Lower-Middle | 1,085 | 53,826.08 | 72,244.98 |
| Upper-Middle | 1,075 | 69,939.67 | 99,592.78 |
| High Price | 1,078 | 185,839.51 | 290,744.37 |

### Observed Failure Cases

1. **High-value properties:** The high-price group has considerably larger MAE and RMSE than the other groups.
2. **Large residuals:** A small number of properties have very large prediction errors.
3. **Expensive-house underprediction:** The actual-versus-predicted analysis shows that some expensive properties are underpredicted.
4. **Uneven error spread:** Prediction errors become more dispersed at higher predicted prices.

These observations show that overall performance does not guarantee equal accuracy across every property-price range.

---

## Prediction System and Model Saving

The final trained preprocessing and prediction pipeline was saved using Joblib.

**Saved model location:**

` saved_models/best_house_price_model.pkl `

The saved pipeline includes the fitted preprocessing transformations and the selected Random Forest Regressor.

### Loading the Saved Model

```python
import joblib

loaded_model = joblib.load(
    "saved_models/best_house_price_model.pkl"
)
```

### Reusable Prediction Function

A reusable prediction function was developed to accept property information in a Pandas DataFrame, validate the required input columns, and generate a predicted house price.

The function checks:

- Input data type.
- Missing required features.
- Unexpected additional features.
- Correct feature ordering.

The complete model pipeline was reloaded and tested. Predictions from the loaded model matched the predictions from the original fitted pipeline.

### Illustrative Prediction Examples

The notebook also demonstrates batch prediction using sample property inputs.

| Sample | Bedrooms | Bathrooms | Living Area (sqft) | Grade | Predicted Price (USD) |
|---|---:|---:|---:|---:|---:|
| House 1 | 3 | 2 | 1,800 | 7 | 559,210.13 |
| House 2 | 4 | 3 | 2,500 | 8 | 637,387.71 |
| House 3 | 2 | 1 | 1,000 | 6 | 415,241.77 |

These are illustrative sample inputs used to demonstrate the prediction function. They are not verified market valuations for actual properties.

---

## Limitations and Assumptions

Despite achieving good overall test performance, the model has several limitations.

### 1. Historical Dataset

The dataset covers sales from May 2014 to May 2015. It does not represent current housing market prices.

### 2. Geographical Scope

The dataset contains properties from King County, Washington, USA. The model should not be assumed to generalize to other regions.

### 3. External Factors

The model does not include every factor that may affect house prices, such as:

- Interest rates.
- Economic conditions.
- Local employment trends.
- School quality.
- Future infrastructure development.
- Current neighborhood changes.

### 4. High-Value Property Predictions

The model shows larger errors for expensive properties. A relatively small number of high-priced observations may also limit its ability to learn all characteristics of this segment.

### 5. Feature Relationships

Some property features are correlated. Feature importance scores can be affected by these relationships and should not be interpreted as causal effects.

### 6. Regression Assumptions and Error Behaviour

The residual analysis suggests increasing error spread at higher predicted prices. This indicates that prediction errors may not have constant variance across the full price range.

### 7. Generalization

The model's performance is measured on a held-out sample from the same historical dataset. Performance on newer properties, different markets, or future sale periods is not guaranteed.

---

## Repository Structure

```text
House_price_prediction/
│
├── House_price_prediction.ipynb
├── README.md
├── requirements.txt
│
├── saved_models/
│   └── best_house_price_model.pkl
│
└── visualizations/
    │
    ├── eda/
    │
    ├── correlation/
    │
    ├── model_evaluation/
    │   ├── actual_vs_predicted.png
    │   ├── error_by_price_group.png
    │   ├── model_comparison_rmse.png
    │   ├── residual_distribution.png
    │   └── residuals_vs_predicted.png
    │
    └── feature_importance/
        ├── impurity_feature_importance.png
        └── permutation_feature_importance.png
```

---

## Installation and Execution

### Option 1: Google Colab

1. Open the project notebook `House_price_prediction.ipynb`.
2. Upload the `kc_house_data.csv` dataset to the Colab environment.
3. Ensure that the dataset is available at `/content/kc_house_data.csv`.
4. Run the notebook cells in order.
5. Review the data analysis, model comparison, evaluation charts and final results.

### Option 2: Run Locally

**1. Clone the repository**

```bash
git clone https://github.com/Harshiii3110/House_price_prediction.git
```

**2. Navigate to the project directory**

```bash
cd House_price_prediction
```

**3. Install the required dependencies**

```bash
pip install -r requirements.txt
```

**4. Download the dataset**

Place `kc_house_data.csv` in the working directory or update the dataset path in the notebook.

**5. Open the notebook**

```bash
jupyter notebook House_price_prediction.ipynb
```

**6. Execute the notebook**

Run the cells sequentially to reproduce the analysis and model evaluation.

---

## Future Improvements

Potential improvements include:

- Incorporating more recent housing data.
- Including additional neighbourhood and economic indicators.
- Exploring advanced ensemble methods such as Gradient Boosting and XGBoost.
- Performing more extensive hyperparameter optimization.
- Investigating approaches to improve predictions for expensive properties.
- Evaluating model performance on a separate time-based dataset.
- Developing an interactive web application for house price estimation.
- Monitoring model performance as new housing data becomes available.

---

## Conclusion

This project successfully demonstrates an end-to-end Machine Learning workflow for residential house price prediction.

The work covers data understanding, statistical profiling, exploratory data analysis, feature engineering, data preprocessing, baseline development, regression model comparison, cross-validation, hyperparameter tuning, model evaluation, feature importance, error analysis, and model deployment through a reusable prediction pipeline.

Five models were evaluated, and the tuned Random Forest Regressor achieved the strongest overall cross-validation performance.

The final model obtained:

- **Test MAE:** USD 94,520.46
- **Test RMSE:** USD 163,236.45
- **Test R²:** 0.8237

The project also demonstrates the importance of comparing against a baseline, preventing data leakage, analyzing prediction errors, and documenting the limitations of a Machine Learning model.

Overall, this project demonstrates the complete Machine Learning lifecycle, from raw housing data to a saved and reusable regression prediction system.

---

<div align="center">

**Project:** House Price Prediction  
**Domain:** Machine Learning  
**Problem Type:** Regression  
**Notebook:** `House_price_prediction.ipynb`

</div>
