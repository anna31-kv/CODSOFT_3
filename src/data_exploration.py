
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. CREATE OUTPUT FOLDERS
# --------------------------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv("data/Churn_Modelling.csv")

print("\nDATASET INFORMATION")
print("-------------------------")
print("Dataset Shape:", df.shape)
print("\nFirst Five Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

print("\nChurn Distribution:")
print(df["Exited"].value_counts())

# --------------------------------------------------
# 3. EXPLORATORY DATA ANALYSIS
# --------------------------------------------------

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Exited")
plt.title("Customer Churn Distribution")
plt.xlabel("Exited (0 = Stayed, 1 = Churned)")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("outputs/churn_distribution.png", dpi=300)
plt.close()

print("\nChurn Percentage:")
print(df["Exited"].value_counts(normalize=True) * 100)

# --------------------------------------------------
# 4. DATA CLEANING
# --------------------------------------------------

# Remove unnecessary identifier columns
df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])

# Separate features and target
X = df.drop(columns=["Exited"])
y = df["Exited"]

# --------------------------------------------------
# 5. TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTRAIN-TEST SPLIT")
print("-------------------------")
print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# --------------------------------------------------
# 6. ENCODE CATEGORICAL VARIABLES
# --------------------------------------------------

encoder = OneHotEncoder(
    drop="first",
    handle_unknown="ignore",
    sparse_output=False
)

X_train_encoded = encoder.fit_transform(
    X_train[["Geography", "Gender"]]
)

X_test_encoded = encoder.transform(
    X_test[["Geography", "Gender"]]
)

# Remove original categorical columns
X_train_num = X_train.drop(columns=["Geography", "Gender"])
X_test_num = X_test.drop(columns=["Geography", "Gender"])

# Combine numerical and encoded features
X_train_final = np.concatenate(
    [X_train_num.to_numpy(), X_train_encoded],
    axis=1
)

X_test_final = np.concatenate(
    [X_test_num.to_numpy(), X_test_encoded],
    axis=1
)

print("\nENCODING COMPLETED")
print("Training Shape:", X_train_final.shape)
print("Testing Shape:", X_test_final.shape)

# --------------------------------------------------
# 7. FEATURE SCALING
# --------------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_final)
X_test_scaled = scaler.transform(X_test_final)

print("\nFEATURE SCALING COMPLETED")

# --------------------------------------------------
# 8. TRAIN LOGISTIC REGRESSION MODEL
# --------------------------------------------------

logistic_model = LogisticRegression(
    random_state=42,
    class_weight="balanced",
    max_iter=1000
)

logistic_model.fit(X_train_scaled, y_train)

print("\nLogistic Regression Training Completed!")

# --------------------------------------------------
# 9. TRAIN RANDOM FOREST MODEL
# --------------------------------------------------

rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

rf_model.fit(X_train_scaled, y_train)

print("Random Forest Training Completed!")

# --------------------------------------------------
# 10. EVALUATE BOTH MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": logistic_model,
    "Random Forest": rf_model
}

results = []

for model_name, model in models.items():

    y_pred = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print("\n" + "=" * 45)
    print(model_name.upper())
    print("=" * 45)

    print("\nAccuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Generate confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    print("Confusion Matrix:")
    print(cm)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Stayed (0)", "Churned (1)"],
        yticklabels=["Stayed (0)", "Churned (1)"]
    )

    plt.title("Confusion Matrix - " + model_name)
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_")
    plt.savefig(
        f"outputs/confusion_matrix_{filename}.png",
        dpi=300
    )
    plt.close()

# --------------------------------------------------
# 11. MODEL COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\nFINAL MODEL COMPARISON")
print("-------------------------")
print(results_df.to_string(index=False))

results_df.to_csv("outputs/model_comparison.csv", index=False)

# --------------------------------------------------
# 12. SAVE TRAINED MODELS AND PREPROCESSING OBJECTS
# --------------------------------------------------

joblib.dump(
    logistic_model,
    "models/logistic_regression_model.pkl"
)

joblib.dump(
    rf_model,
    "models/random_forest_model.pkl"
)

# Save preprocessing objects with the models
joblib.dump(
    {
        "encoder": encoder,
        "scaler": scaler,
        "feature_columns": list(X.columns),
        "numerical_columns": list(X_train_num.columns),
        "categorical_columns": ["Geography", "Gender"]
    },
    "models/preprocessing_objects.pkl"
)

print("\nAll models and preprocessing objects saved successfully!")

print("\nPROJECT EXECUTION COMPLETED!")
