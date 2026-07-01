import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier

# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv("dataset.csv", low_memory=False)

print("Original Dataset Shape:", df.shape)

# ==========================================
# Remove Duplicate Header Rows
# ==========================================

df = df[df["Status"] != "Status"]

# ==========================================
# Convert Every Column to Numeric
# ==========================================

for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# ==========================================
# Remove Invalid Rows
# ==========================================

df = df.dropna()

# ==========================================
# Convert Status to Integer
# ==========================================

df["Status"] = df["Status"].astype(int)

print("\nClean Dataset Shape:", df.shape)

print("\nClass Distribution")
print(df["Status"].value_counts())

# Save cleaned dataset
df.to_csv("dataset_clean.csv", index=False)

# ==========================================
# Features & Target
# ==========================================

X = df.drop("Status", axis=1)
y = df["Status"]

num_classes = y.nunique()

# ==========================================
# Train Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# ==========================================
# XGBoost Model
# ==========================================

model = XGBClassifier(

    objective="multi:softmax",
    num_class=num_classes,

    n_estimators=500,

    learning_rate=0.05,

    max_depth=8,

    min_child_weight=2,

    subsample=0.9,

    colsample_bytree=0.9,

    gamma=0.1,

    reg_alpha=0.2,

    reg_lambda=2,

    eval_metric="mlogloss",

    random_state=42,

    tree_method="hist",

    n_jobs=-1
)

# ==========================================
# Train
# ==========================================

print("\nTraining Model...\n")

model.fit(X_train, y_train)

# ==========================================
# Prediction
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# Metrics
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

print("=" * 35)
print("MODEL PERFORMANCE")
print("=" * 35)

print(f"Accuracy : {accuracy*100:.2f}%")
print(f"Precision: {precision*100:.2f}%")
print(f"Recall   : {recall*100:.2f}%")
print(f"F1 Score : {f1*100:.2f}%")

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

# ==========================================
# Feature Importance
# ==========================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features")
print(importance.head(10))

# ==========================================
# Save Model
# ==========================================

joblib.dump(model, "model.pkl")

print("\nModel trained successfully!")
print("Model saved as model.pkl")
print("Clean dataset saved as dataset_clean.csv")