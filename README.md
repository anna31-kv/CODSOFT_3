# Customer Churn Prediction Using Machine Learning

## 1. Project Overview

Customer churn refers to customers discontinuing their relationship with a company or service provider. Predicting customer churn helps businesses identify customers who are likely to leave and take preventive measures to retain them.

This project uses Machine Learning classification algorithms to predict whether a bank customer is likely to leave the bank based on customer information and account details.

## 2. Dataset

The project uses the **Churn_Modelling.csv** dataset, containing 10,000 customer records and 14 columns.

Important features include:
- Credit Score
- Geography
- Gender
- Age
- Tenure
- Account Balance
- Number of Products
- Credit Card Status
- Active Membership
- Estimated Salary

**Target variable:** Exited  
- 0 – Customer stayed
- 1 – Customer churned

The dataset contains approximately 79.63% customers who stayed and 20.37% customers who churned.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Visual Studio Code

## 4. Project Workflow

1. Data loading and exploration
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Removal of unnecessary identifier columns
5. Categorical feature encoding using One-Hot Encoding
6. Train-test splitting
7. Feature scaling using StandardScaler
8. Model training
9. Model evaluation
10. Model comparison and saving

## 5. Machine Learning Algorithms

### Logistic Regression
A supervised classification algorithm used to predict the probability of a customer churning.

### Random Forest Classifier
An ensemble learning algorithm that combines multiple decision trees to improve classification performance.

Class weighting is used to address the imbalance between customers who stayed and customers who churned.

## 6. Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Since customer churn is an imbalanced classification problem, recall and F1-score are particularly important alongside accuracy.

## 7. Project Structure

```text
CodSoft-Task3-CustomerChurn/
│
├── data/
│   └── Churn_Modelling.csv
│
├── models/
│   ├── logistic_regression_model.pkl
│   ├── random_forest_model.pkl
│   └── preprocessing_objects.pkl
│
├── outputs/
│   ├── churn_distribution.png
│   ├── confusion_matrix_logistic_regression.png
│   ├── confusion_matrix_random_forest.png
│   └── model_comparison.csv
│
├── notebook/
├── src/
│   └── data_exploration.py
│
├── README.md
└── requirements.txt
```

## 8. How to Run the Project

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Python script from the project root:

```bash
python -m src.data_exploration
```

The trained models, evaluation results and visualizations will be saved in their respective folders.

## 9. Conclusion

This project demonstrates how Machine Learning can be used to predict customer churn. Logistic Regression and Random Forest are trained and evaluated using multiple performance metrics.

The comparison helps identify the model that better detects customers who are likely to leave. Such predictions can help businesses develop customer retention strategies and reduce customer loss.

## 10. Future Scope

- Develop a web-based interface for customer churn prediction.
- Experiment with additional classification algorithms.
- Tune model hyperparameters to improve performance.
- Deploy the trained model for real-time predictions.
