
# Medical Insurance Cost Prediction

## 1. Project Overview

This project uses Data Analysis and Machine Learning to examine factors associated with medical insurance charges and predict the estimated cost of medical insurance for individuals.

The project uses Python and several machine learning techniques to analyse customer information and develop a predictive model.

## 2. Problem Statement

Medical insurance charges can differ significantly from one individual to another. Factors such as age, body mass index (BMI), smoking status, and number of children may be associated with these differences.

Understanding these factors and estimating insurance charges can be challenging without analysing historical data.

This project addresses that challenge by using data analysis and machine learning to identify important patterns and predict medical insurance charges.

## 3. Project Objectives

The objectives of this project are to:

- Explore and understand the medical insurance dataset.
- Clean and prepare the data for analysis.
- Identify relationships between customer characteristics and insurance charges.
- Visualise important patterns and trends.
- Train and evaluate different regression models.
- Select the best-performing model for prediction.
- Develop an interactive Streamlit application for estimating insurance charges.

## 4. Proposed Solution

The project uses Exploratory Data Analysis (EDA) and machine learning regression techniques to understand insurance charge patterns and predict estimated medical insurance costs.

A Gradient Boosting Regressor was selected as the final model based on its performance during evaluation.

The trained model was integrated into a Streamlit web application where users can enter customer information and receive an estimated insurance charge.

## 5. Dataset Description

The dataset used for this project is the Medical Insurance Cost dataset (`insurance.csv`).

It originally contained 1,338 records and 7 columns:

- age
- sex
- bmi
- children
- smoker
- region
- charges

The `charges` column is the target variable the machine learning models were trained to predict.

## 6. Data Cleaning and Preparation

The following preprocessing activities were performed:

- Inspected the dataset structure and data types.
- Checked for missing values.
- Identified and removed one duplicate record.
- Confirmed that the cleaned dataset contained 1,337 records.
- Investigated potential outliers in BMI and insurance charges.
- Retained valid outliers because unusually high values can represent genuine insurance costs.
- Applied one-hot encoding to categorical variables.
- Separated the independent variables (features) from the target variable (`charges`).
- Split the dataset into 80% training data and 20% testing data.

## 7. Exploratory Data Analysis: Key Findings

The exploratory analysis revealed the following:

1. **Smoking Status:** Smoking status had a strong positive association with insurance charges. Smokers generally had considerably higher insurance costs than non-smokers.

2. **Age:** Insurance charges generally increased with age, although there was variation among individuals.

3. **Body Mass Index (BMI):** BMI showed a positive but weaker relationship with insurance charges compared with smoking status.

4. **Number of Children:** The number of children showed only a weak relationship with insurance charges.

5. **Sex and Region:** Differences in charges across sex and residential regions were relatively small compared with the differences associated with smoking status.

6. **Insurance Charges Distribution:** The distribution of insurance charges was right-skewed, meaning that most individuals had lower charges while a smaller group had much higher charges.

Overall, smoking status, BMI and age emerged as important variables associated with medical insurance charges.

## 8. Machine Learning Model Development

Four regression algorithms were trained and evaluated:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor

The dataset was divided into 80% training data and 20% testing data.

The models were evaluated using three regression metrics:

- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted insurance charges.
- **Root Mean Squared Error (RMSE):** Measures prediction errors while giving greater weight to larger errors.
- **R-squared (R²):** Measures how much variation in insurance charges is explained by the model.

## 9. Model Evaluation Results

The models produced the following results:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Gradient Boosting | 2517.47 | 4268.28 | 0.9009 |
| Random Forest | 2631.95 | 4696.32 | 0.8800 |
| Decision Tree | 2713.54 | 5761.39 | 0.8194 |
| Linear Regression | 4177.05 | 5956.34 | 0.8069 |

## 10. Final Model Selection

Gradient Boosting Regressor was selected as the final model because it achieved:

- The lowest Mean Absolute Error (MAE) of approximately 2517.47.
- The lowest Root Mean Squared Error (RMSE) of approximately 4268.28.
- The highest R-squared score of approximately 0.9009 (90.09%).

This indicates that the model explains approximately 90.09% of the variation in insurance charges in the test dataset.

## 11. Feature Importance

The Gradient Boosting model identified the following important features:

| Feature | Importance |
|---|---:|
| Smoker status | 0.6722 |
| BMI | 0.1875 |
| Age | 0.1234 |
| Children | 0.0146 |
| Region (Southwest) | 0.0009 |
| Sex | 0.0007 |
| Region (Northwest) | 0.0004 |
| Region (Southeast) | 0.0003 |

Smoking status was the most influential feature in the model, followed by BMI and age.

These importance values describe how the trained model uses the features; they do not establish cause and effect.

## 12. Streamlit Application

A web application was developed using Streamlit to make the trained machine learning model accessible and interactive.

The application allows users to enter:

- Age
- Sex
- Body Mass Index (BMI)
- Number of children
- Smoking status
- Residential region

After entering these details, users can click the **Predict Insurance Cost** button to receive an estimated medical insurance charge.

The application uses the saved Gradient Boosting model and its feature names to generate predictions.

### Running the Application

To run the application locally:

1. Open the project folder in VS Code.
2. Activate the project's virtual environment.
3. Open the VS Code terminal.
4. Run the following command:

```bash
python -m streamlit run insurance_app.py
```

5. Open the local URL displayed in the terminal, usually `http://localhost:8501`.

## 13. Project Limitations

Despite achieving good predictive performance, the project has some limitations:

- The dataset contains only 1,337 records, which may not represent every population.
- The dataset contains a limited number of explanatory variables.
- The model may produce larger prediction errors for individuals with unusually high insurance charges.
- The model's performance on this dataset does not guarantee similar results on new populations or insurance markets.
- Feature importance indicates predictive contribution, not causation.
- The predicted charges are estimates based on historical dataset patterns, not actual insurance quotations.

## 14. Recommendations

Based on the findings, the following recommendations are suggested:

- Further investigate the relationship between smoking status and medical insurance charges.
- Consider additional variables that may improve prediction accuracy.
- Test the model on larger and more diverse datasets.
- Monitor prediction errors, especially for individuals with high insurance charges.
- Use the application as an estimation tool rather than a replacement for professional insurance assessment.

## 15. Final Conclusion

This project successfully applied data analysis and machine learning techniques to investigate medical insurance charges and develop a predictive model.

Four regression algorithms were trained and evaluated. Gradient Boosting Regressor achieved the best performance, with an R-squared score of approximately 90.09%, MAE of 2517.47 and RMSE of 4268.28.

The analysis identified smoking status, BMI and age as the most influential features used by the model.

Finally, the trained model was integrated into an interactive Streamlit application that allows users to estimate medical insurance charges using customer information.

The project demonstrates how data analysis, visualisation and machine learning can be combined to generate useful insights and support cost estimation.
