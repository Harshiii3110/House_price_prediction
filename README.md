\# House Price Prediction



\## Project Overview



House Price Prediction is a Machine Learning regression project that predicts residential house prices using the King County House Sales dataset.



The project focuses on understanding housing data, performing exploratory data analysis, preparing relevant features, building regression models, comparing their performance, and selecting the best-performing model for price prediction.



The final model uses a tuned Random Forest Regressor and achieves an R² score of \*\*0.8237\*\* on the test dataset.



\## Project Objectives



\- Analyze residential housing data through Exploratory Data Analysis (EDA).

\- Identify important factors influencing house prices.

\- Handle missing values and prepare numerical and categorical features.

\- Apply feature engineering and feature scaling.

\- Build and compare multiple regression models.

\- Evaluate models using MAE, RMSE and R².

\- Perform cross-validation and hyperparameter tuning.

\- Identify important features using feature importance techniques.

\- Develop a reusable house price prediction pipeline.



\## Dataset Description



\*\*Dataset:\*\* King County House Sales



The dataset contains residential property sales information from King County, Washington, USA.



| Attribute | Description |

|---|---|

| Original records | 21,613 |

| Original features | 21 |

| Target variable | `price` |

| Data period | May 2014 – May 2015 |

| Problem type | Supervised Learning – Regression |



The dataset includes information such as bedrooms, bathrooms, living area, lot size, house grade, condition, location and sale price.



The dataset file is not included in this repository. Upload `kc\_house\_data.csv` to the notebook environment before running the analysis.



\## Technologies and Libraries



\*\*Programming Language:\*\* Python



\*\*Libraries Used:\*\*

\- NumPy

\- Pandas

\- Matplotlib

\- Seaborn

\- Scikit-learn

\- SciPy

\- Joblib



\## Project Workflow



\### 1. Data Loading and Understanding

\- Loaded the King County House Sales dataset.

\- Examined dataset dimensions, data types and statistical summaries.

\- Identified missing values and duplicate records.

\- Checked unusual and potentially invalid observations.



\### 2. Data Cleaning and Preprocessing

\- Assessed data quality and handled invalid values.

\- Examined numerical and categorical features.

\- Applied appropriate imputation strategies.

\- Used numerical scaling and categorical encoding.

\- Built preprocessing pipelines using ColumnTransformer.



\### 3. Exploratory Data Analysis

\- Analyzed house price distributions.

\- Studied numerical and categorical features.

\- Examined relationships between property characteristics and prices.

\- Performed correlation analysis.

\- Investigated multicollinearity and outliers.

\- Explored geographical and temporal patterns.



\### 4. Feature Engineering

Created additional features to improve the representation of housing characteristics, including:

\- House age

\- Renovation indicators

\- Years since renovation

\- Lot-to-living-area ratio

\- Basement percentage

\- Living area per bedroom

\- Zipcode region



\### 5. Model Development



The following regression algorithms were implemented and evaluated:



\- Dummy Regressor (Baseline)

\- Linear Regression

\- Ridge Regression

\- Decision Tree Regressor

\- Random Forest Regressor



\### 6. Cross-Validation and Hyperparameter Tuning



\- Applied 5-fold cross-validation.

\- Used GridSearchCV for Ridge and Decision Tree tuning.

\- Used RandomizedSearchCV for Random Forest tuning.

\- Compared model performance using cross-validation metrics.

\- Selected the tuned Random Forest Regressor as the final model.



\### 7. Model Evaluation



The models were evaluated using:



\- \*\*Mean Absolute Error (MAE):\*\* Measures the average absolute prediction error.

\- \*\*Root Mean Squared Error (RMSE):\*\* Measures prediction error while penalizing larger errors.

\- \*\*R² Score:\*\* Measures the proportion of target variance explained by the model.



\### 8. Feature Importance



Used two approaches to understand the contribution of input features:



\- Impurity-based feature importance

\- Permutation feature importance



\## Model Performance



\### Initial Model Comparison



| Model | MAE (USD) | RMSE (USD) | R² |

|---|---:|---:|---:|

| Linear Regression | 97,600.85 | 168,401.89 | 0.81 |

| Ridge Regression | 97,627.59 | 168,503.54 | 0.81 |

| Random Forest | 98,136.86 | 174,383.86 | 0.80 |

| Decision Tree | 104,655.12 | 209,948.71 | 0.71 |

| Dummy Regressor | 239,998.84 | 388,987.48 | -0.00 |



\### Final Model: Tuned Random Forest Regressor



The tuned Random Forest model achieved the following results:



| Evaluation Metric | Cross-Validation | Test Dataset |

|---|---:|---:|

| MAE | 89,002.07 | 94,520.46 |

| RMSE | 155,502.01 | 163,236.45 |

| R² | 0.81 | 0.8237 |



\*\*Final Test R² Score: 0.8237\*\*



The final model explains approximately 82.37% of the variation in house prices in the test dataset.



\## Visualizations



\### Exploratory Data Analysis



\*\*House Price Distribution\*\*



!\[House Price Distribution](visualizations/eda/price\_distribution.png)



\*\*Living Area vs House Price\*\*



!\[Living Area vs House Price](visualizations/eda/living\_area\_vs\_price.png)



\*\*House Price Across Grades\*\*



!\[House Price Across Grades](visualizations/eda/price\_by\_grade.png)



\*\*Bedroom Distribution\*\*



!\[Bedroom Distribution](visualizations/eda/bedroom\_distribution.png)



\### Correlation Analysis



\*\*Correlation Heatmap\*\*



!\[Correlation Heatmap](visualizations/correlation/correlation\_heatmap.png)



\### Model Evaluation



\*\*Actual vs Predicted Prices\*\*



!\[Actual vs Predicted](visualizations/model\_evaluation/actual\_vs\_predicted.png)



\*\*Residual Distribution\*\*



!\[Residual Distribution](visualizations/model\_evaluation/residual\_distribution.png)



\*\*Residuals vs Predicted Prices\*\*



!\[Residuals vs Predicted](visualizations/model\_evaluation/residuals\_vs\_predicted.png)



\*\*Error Across Price Groups\*\*



!\[Error by Price Group](visualizations/model\_evaluation/error\_by\_price\_group.png)



\*\*Model Comparison\*\*



!\[Model Comparison](visualizations/model\_evaluation/model\_comparison\_rmse.png)



\### Feature Importance



\*\*Impurity-Based Feature Importance\*\*



!\[Impurity Feature Importance](visualizations/feature\_importance/impurity\_feature\_importance.png)



\*\*Permutation Feature Importance\*\*



!\[Permutation Feature Importance](visualizations/feature\_importance/permutation\_feature\_importance.png)



\## Key Findings



\- Living area is one of the most influential features in predicting house prices.

\- Property grade and geographical location also play important roles.

\- Features such as latitude, longitude and zipcode region contribute useful location information.

\- The tuned Random Forest model achieved the best overall cross-validation performance among the evaluated models.

\- Prediction errors were larger for high-priced properties.



\## Saved Model



The final trained model is saved using Joblib.



\*\*Model path:\*\*



`saved\_models/best\_house\_price\_model.pkl`



The saved file contains the complete preprocessing and prediction pipeline.



It can be loaded using:



```python

import joblib



model = joblib.load("saved\_models/best\_house\_price\_model.pkl")

```



The model expects the same 21 input features and their corresponding names used during training.



\## Repository Structure



```text

House\_price\_prediction/

│

├── House\_price\_prediction.ipynb

├── README.md

├── requirements.txt

│

├── saved\_models/

│   └── best\_house\_price\_model.pkl

│

└── visualizations/

&#x20;   ├── eda/

&#x20;   ├── correlation/

&#x20;   ├── model\_evaluation/

&#x20;   └── feature\_importance/

```



\## How to Run the Project



1\. Clone the repository:



```bash

git clone <YOUR\_REPOSITORY\_URL>

```



2\. Navigate to the project directory:



```bash

cd House\_price\_prediction

```



3\. Install the required dependencies:



```bash

pip install -r requirements.txt

```



4\. Download the King County House Sales dataset and place `kc\_house\_data.csv` in the notebook's working directory.



5\. Open `House\_price\_prediction.ipynb` in Google Colab or Jupyter Notebook.



6\. Execute the notebook cells in order to perform data analysis, preprocessing, model training and evaluation.



\## Limitations



\- The dataset represents historical house sales from May 2014 to May 2015.

\- The model focuses only on King County, Washington.

\- Current market conditions and external economic factors are not included.

\- High-priced properties have comparatively larger prediction errors.

\- Feature importance indicates predictive contribution, not causation.

\- Predictions for other geographical regions or different market periods may not generalize reliably.



\## Future Improvements



\- Incorporate more recent housing datasets.

\- Explore additional geographical and economic features.

\- Experiment with advanced ensemble algorithms.

\- Perform broader hyperparameter optimization.

\- Improve prediction accuracy for high-value properties.

\- Develop an interactive house price prediction application.



\## Conclusion



This project demonstrates an end-to-end Machine Learning workflow for residential house price prediction, covering data understanding, cleaning, exploratory analysis, feature engineering, preprocessing, model development, cross-validation, hyperparameter tuning and evaluation.



The tuned Random Forest Regressor achieved a test R² score of 0.8237, making it the selected model for this project.



\---



\*\*Project:\*\* House Price Prediction  

\*\*Domain:\*\* Machine Learning  

\*\*Problem Type:\*\* Regression  

\*\*Language:\*\* Python

