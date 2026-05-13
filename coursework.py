# ============================================================
# MOBILE MONEY FRAUD DETECTION PROJECT
# Complete End-to-End Python Code
# ============================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

import joblib
import tkinter as tk
from tkinter import messagebox

# ============================================================
# LOAD DATASET
# ============================================================

file_path = "Financial_Transactions.csv"

df = pd.read_csv(file_path)

# ============================================================
# DISPLAY BASIC INFORMATION
# ============================================================

print("\n================ HEAD =================")
print(df.head())

print("\n================ INFO =================")
print(df.info())

print("\n================ SHAPE =================")
print(df.shape)

print("\n================ DESCRIBE =================")
print(df.describe())

# ============================================================
# CHECK MISSING VALUES
# ============================================================

print("\n================ MISSING VALUES =================")
print(df.isnull().sum())

# ============================================================
# HANDLE MISSING VALUES
# ============================================================

# Fill missing numerical values with median
numerical_columns = df.select_dtypes(include=np.number).columns

for col in numerical_columns:
    df[col].fillna(df[col].median(), inplace=True)

# Fill missing categorical values with mode
categorical_columns = df.select_dtypes(include='object').columns

for col in categorical_columns:
    df[col].fillna(df[col].mode()[0], inplace=True)

# ============================================================
# REMOVE DUPLICATES
# ============================================================

print("\nDuplicate Rows Before Removal:", df.duplicated().sum())

df.drop_duplicates(inplace=True)

print("Duplicate Rows After Removal:", df.duplicated().sum())

# ============================================================
# CHECK NEGATIVE VALUES IN BALANCE COLUMNS
# ============================================================

balance_columns = [
    'oldbalanceOrg',
    'newbalanceOrig',
    'oldbalanceDest',
    'newbalanceDest'
]

for col in balance_columns:
    if col in df.columns:
        df[col] = df[col].abs()

# ============================================================
# OUTLIER DETECTION & TREATMENT USING IQR
# ============================================================

if 'amount' in df.columns:

    Q1 = df['amount'].quantile(0.25)
    Q3 = df['amount'].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Cap outliers
    df['amount'] = np.where(
        df['amount'] > upper_bound,
        upper_bound,
        df['amount']
    )

# ============================================================
# LABEL ENCODING
# ============================================================

label_encoder = LabelEncoder()

for col in categorical_columns:
    df[col] = label_encoder.fit_transform(df[col])

# ============================================================
# DROP UNNECESSARY COLUMNS
# ============================================================

columns_to_drop = ['nameOrig', 'nameDest']

for col in columns_to_drop:
    if col in df.columns:
        df.drop(col, axis=1, inplace=True)

# ============================================================
# EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

# Fraud Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='isFraud', data=df)
plt.title('Fraud vs Non-Fraud Transactions')
plt.xlabel('Fraud')
plt.ylabel('Count')
plt.show()

# Transaction Type Distribution
if 'type' in df.columns:

    plt.figure(figsize=(8, 5))
    sns.countplot(x='type', hue='isFraud', data=df)
    plt.title('Transaction Type Distribution')
    plt.show()

# Histogram of Amount
plt.figure(figsize=(8, 5))
sns.histplot(df['amount'], bins=50, kde=True)
plt.title('Transaction Amount Distribution')
plt.xlabel('Amount')
plt.show()

# Boxplot
plt.figure(figsize=(8, 5))
sns.boxplot(x=df['amount'])
plt.title('Boxplot of Transaction Amount')
plt.show()

# Correlation Heatmap
plt.figure(figsize=(12, 8))

correlation_matrix = df.corr()

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title('Correlation Heatmap')
plt.show()

# Pairplot
selected_columns = []

for col in [
    'amount',
    'oldbalanceOrg',
    'newbalanceOrig',
    'isFraud'
]:
    if col in df.columns:
        selected_columns.append(col)

sns.pairplot(df[selected_columns], hue='isFraud')
plt.show()

# ============================================================
# STATISTICAL SUMMARY
# ============================================================

print("\n================ STATISTICAL SUMMARY =================")

print("Mean Amount:", df['amount'].mean())
print("Median Amount:", df['amount'].median())
print("Mode Amount:", df['amount'].mode()[0])
print("Standard Deviation:", df['amount'].std())

# ============================================================
# DEFINE FEATURES & TARGET
# ============================================================

X = df.drop('isFraud', axis=1)
y = df['isFraud']

# ============================================================
# FEATURE SCALING
# ============================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# ============================================================
# MODEL BUILDING - RANDOM FOREST
# ============================================================

rf_model = RandomForestClassifier(random_state=42)

# ============================================================
# HYPERPARAMETER TUNING
# ============================================================

param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [5, 10],
    'min_samples_split': [2, 5]
}

grid_search = GridSearchCV(
    estimator=rf_model,
    param_grid=param_grid,
    cv=3,
    scoring='f1',
    n_jobs=-1
)

# ============================================================
# TRAIN MODEL
# ============================================================

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

print("\n================ BEST PARAMETERS =================")
print(grid_search.best_params_)

# ============================================================
# PREDICTIONS
# ============================================================

y_pred = best_model.predict(X_test)

# ============================================================
# MODEL EVALUATION
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

print("\n================ MODEL ACCURACY =================")
print("Accuracy:", accuracy)

print("\n================ CLASSIFICATION REPORT =================")
print(classification_report(y_test, y_pred))

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')

plt.show()

# ============================================================
# ROC CURVE
# ============================================================

probabilities = best_model.predict_proba(X_test)[:, 1]

fpr, tpr, thresholds = roc_curve(y_test, probabilities)

roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 4))

plt.plot(
    fpr,
    tpr,
    label='ROC Curve (AUC = %0.2f)' % roc_auc
)

plt.plot([0, 1], [0, 1], linestyle='--')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')

plt.legend()

plt.show()

# ============================================================
# FRAUD PERCENTAGE PIE CHART
# ============================================================

fraud_counts = df['isFraud'].value_counts()

plt.figure(figsize=(6, 6))

plt.pie(
    fraud_counts,
    labels=['Legitimate', 'Fraud'],
    autopct='%1.1f%%'
)

plt.title('Fraud Percentage Distribution')

plt.show()

# ============================================================
# FEATURE IMPORTANCE
# ============================================================

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': best_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

plt.figure(figsize=(10, 6))

sns.barplot(
    x='Importance',
    y='Feature',
    data=feature_importance
)

plt.title('Feature Importance')

plt.show()

# ============================================================
# SAVE MODEL & SCALER
# ============================================================

joblib.dump(best_model, 'fraud_detection_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("\nModel and scaler saved successfully.")

# ============================================================
# LOAD MODEL & SCALER
# ============================================================

model = joblib.load('fraud_detection_model.pkl')
loaded_scaler = joblib.load('scaler.pkl')

# ============================================================
# GUI DEVELOPMENT USING TKINTER
# ============================================================

window = tk.Tk()

window.title("Fraud Detection System")

window.geometry("450x650")

title_label = tk.Label(
    window,
    text="Mobile Money Fraud Detection",
    font=("Arial", 16, "bold")
)

title_label.pack(pady=10)

# ============================================================
# INPUT FIELDS
# ============================================================

fields = list(X.columns)

entries = {}

for field in fields:

    label = tk.Label(window, text=field)
    label.pack()

    entry = tk.Entry(window, width=30)
    entry.pack(pady=5)

    entries[field] = entry

# PREDICTION FUNCTION

def predict_fraud():
    try:
        values = []
        for field in fields:
            value = float(entries[field].get())
            values.append(value)
        input_data = np.array(values).reshape(1, -1)
        input_scaled = loaded_scaler.transform(input_data)
        prediction = model.predict(input_scaled)
        probability = model.predict_proba(input_scaled)[0][1]
        if prediction[0] == 1:
            result = (
                f"Fraudulent Transaction Detected\n"
                f"Fraud Probability: {probability:.2f}"
            )
        else:
            result = (
                f"Legitimate Transaction\n"
                f"Fraud Probability: {probability:.2f}"
            )
        messagebox.showinfo("Prediction Result", result)
    except Exception as e:
        messagebox.showerror("Error", str(e))

predict_button = tk.Button(
    window,
    text="Predict Fraud",
    command=predict_fraud,
    bg="green",
    fg="white",
    font=("Arial", 12, "bold")
)

predict_button.pack(pady=20)

exit_button = tk.Button(
    window,
    text="Exit",
    command=window.destroy,
    bg="red",
    fg="white",
    font=("Arial", 12, "bold")
)

exit_button.pack(pady=10)

window.mainloop()
