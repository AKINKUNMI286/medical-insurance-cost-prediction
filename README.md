
# Medical Insurance Cost Prediction

## Project Overview

This project uses Python, Data Analysis and Machine Learning to analyse medical insurance charges and predict estimated insurance costs based on individual characteristics.

A Gradient Boosting Regressor was developed as the final predictive model and deployed through an interactive Streamlit application.

## Problem Statement

Medical insurance charges vary among individuals. Understanding the factors associated with these differences can help with cost estimation and data-driven analysis.

This project uses historical insurance data to identify patterns and develop a machine learning model that predicts estimated insurance charges.

## Project Objectives

- Clean and prepare the dataset.
- Perform Exploratory Data Analysis (EDA).
- Identify important factors associated with insurance charges.
- Train and evaluate regression models.
- Develop a predictive model.
- Build an interactive Streamlit application.

## Dataset

The dataset contains 1,338 original records and seven columns:

- Age
- Sex
- BMI
- Children
- Smoker
- Region
- Charges

After removing one duplicate record, 1,337 records remained.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Jupyter Notebook

## Machine Learning Models

Four regression models were developed:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor

## Model Performance

Gradient Boosting achieved the best performance:

| Metric | Result |
|---|---:|
| MAE | 2517.47 |
| RMSE | 4268.28 |
| R² Score | 90.09% |

Smoking status, BMI and age were the most influential features in the final model.

## Streamlit Application

The application allows users to enter:

- Age
- Sex
- BMI
- Number of children
- Smoking status
- Residential region

It then generates an estimated medical insurance cost.

## How to Run the Project

1. Clone or download this repository.
2. Open the project folder in VS Code.
3. Install the required packages:

```bash
pip install -r requirements.txt
```

4. Launch the application:

```bash
streamlit run insurance_app.py
```

If the Windows Streamlit launcher is blocked, try:

```bash
python -m streamlit run insurance_app.py
```

## Project Limitations

- The dataset contains a relatively small number of records.
- Only a limited number of customer characteristics are available.
- Prediction errors may be larger for unusually high insurance charges.
- Predictions are estimates and not actual insurance quotations.

## Conclusion

This project demonstrates how data analysis and machine learning can be used to understand medical insurance charges and build a predictive application.

The Gradient Boosting model achieved an R² score of approximately 90.09%, making it the best-performing model among the four algorithms evaluated.
