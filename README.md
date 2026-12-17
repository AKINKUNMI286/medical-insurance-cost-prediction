# MediPredict – Medical Insurance Cost Prediction

## Project Overview

MediPredict is a machine learning web application that predicts an individual's estimated medical insurance charges based on personal and lifestyle information.

The application uses a trained Gradient Boosting Regression model and provides an interactive dashboard for individual predictions, bulk CSV predictions, data analytics, prediction insights, and PDF reports.

## Problem Statement

Medical insurance costs vary from one individual to another depending on factors such as age, BMI, smoking status, number of children, sex, and geographical region.

Estimating these costs manually can be difficult. This project addresses the problem by developing a machine learning solution that uses historical insurance data to estimate medical insurance charges.

## Project Objectives

- Analyse medical insurance data to identify important cost-related factors.
- Clean and prepare the dataset for machine learning.
- Build and evaluate a regression model.
- Develop an interactive web application for making predictions.
- Allow users to make individual and bulk predictions.
- Present useful insights through interactive visualisations.

## Dataset

The project uses the Medical Cost Personal Dataset (`insurance.csv`).

The original dataset contains 1,338 records and 7 columns.

After removing one duplicate record, the cleaned dataset contains:

- Records: 1,337
- Features: 6 input variables
- Target variable: Medical insurance charges

### Dataset Features

| Feature | Description |
|---|---|
| Age | Age of the individual |
| Sex | Sex of the individual |
| BMI | Body Mass Index |
| Children | Number of dependants |
| Smoker | Smoking status |
| Region | Residential region |
| Charges | Medical insurance cost (target) |

## Data Preprocessing and Analysis

The dataset was examined and prepared before model development.

The process included:

- Checking for missing values.
- Identifying and removing duplicate records.
- Exploring numerical and categorical variables.
- Analysing relationships between personal characteristics and insurance charges.
- Encoding categorical variables for machine learning.
- Splitting the data into training and testing sets.

## Machine Learning Model

The project uses **GradientBoostingRegressor**, an ensemble learning algorithm that combines multiple decision trees to predict continuous numerical values.

The model was trained using the prepared insurance dataset.

### Model Performance

The model achieved the following results on the test dataset:

| Evaluation Metric | Result |
|---|---:|
| R² Score | 0.900856 |
| R² Percentage | 90.09% |
| Mean Absolute Error (MAE) | $2,517.47 |
| Root Mean Squared Error (RMSE) | $4,268.28 |

The R² score indicates that the model explains approximately 90.09% of the variation in insurance charges in the test dataset.

### Important Predictive Features

The model's feature importance analysis identified the following influential variables:

| Feature | Importance |
|---|---:|
| Smoking status | 0.672198 |
| BMI | 0.187525 |
| Age | 0.123421 |
| Children | 0.014558 |
| Southwest | 0.000877 |
| Sex | 0.000718 |
| Northwest | 0.000389 |
| Southeast | 0.000313 |

Smoking status was the most influential feature in the trained model, followed by BMI and age.

Feature importance indicates predictive contribution, not proof of causation.

## Application Features

MediPredict includes seven interactive sections:

1. **Home Dashboard:** Provides an overview of the project and model performance.
2. **Single Prediction:** Estimates insurance costs using individual information.
3. **Bulk CSV Prediction:** Allows users to upload a CSV file and generate multiple predictions.
4. **Analytics:** Displays interactive charts and data exploration.
5. **Prediction Insights:** Highlights important patterns and model insights.
6. **Prediction History:** Displays predictions recorded during the current application session.
7. **About:** Provides information about the project and its development.

The Single Prediction section also supports downloadable PDF prediction reports.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- Plotly
- Joblib
- ReportLab

## Project Structure

```text
medical-insurance-cost-prediction/
│
├── insurance_app.py
├── insurance_model.pkl
├── insurance_features.pkl
├── insurance.csv
├── requirements.txt
└── README.md
```

## How to Run the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/AKINKUNMI286/medical-insurance-cost-p
