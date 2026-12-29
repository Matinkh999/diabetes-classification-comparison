import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

# 1. بارگذاری داده
file_path = "b6907cef4ec8170f353f2b51493c7fa5_77.xlsx"
df = pd.read_excel(file_path, sheet_name="diabetes")

X = df.drop(columns=["sample", "Outcome"]).copy()
y = df["Outcome"].copy()

# 2. تبدیل صفرهای غیرمنطقی به NaN
zero_as_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
X[zero_as_missing] = X[zero_as_missing].replace(0, np.nan)

# 3. مهندسی ویژگی (نمونه)
X_fe = X.copy()
X_fe["Glucose_BMI"] = X_fe["Glucose"] * X_fe["BMI"]
X_fe["Age_Group"] = pd.cut(
    X_fe["Age"], bins=[20, 30, 45, 100], labels=[0, 1, 2]
).astype(float)

# 4. تعریف مدل‌ها
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=42),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        eval_metric="logloss",
        random_state=42,
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}


def evaluate_models(features, title):
  rows = []
  for name, clf in models.items():
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", clf),
    ])
    scores = cross_validate(pipe, features, y, cv=cv, scoring=scoring)
    rows.append({
        "Model": name,
        "Accuracy": scores["test_accuracy"].mean(),
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1": scores["test_f1"].mean(),
        "AUC": scores["test_roc_auc"].mean(),
    })
  result_df = pd.DataFrame(rows).set_index("Model").round(4)
  print(f"\n=== {title} ===")
  print(result_df)
  return result_df


base_results = evaluate_models(X, "بدون مهندسی ویژگی (5-Fold CV)")
fe_results = evaluate_models(X_fe, "با مهندسی ویژگی (5-Fold CV)")
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_val_predict

for name, clf in models.items():
  pipe = Pipeline([
      ("imputer", SimpleImputer(strategy="median")),
      ("scaler", StandardScaler()),
      ("clf", clf),
  ])
  y_pred = cross_val_predict(pipe, X, y, cv=cv, method="predict")
  tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
  print(f"{name} -> TN={tn}, FP={fp}, FN={fn}, TP={tp}")

# استخراج نمونه‌های FP و FN برای بهترین مدل از نظر F1 (مثلاً Random Forest)
rf_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
])
y_pred_rf = cross_val_predict(rf_pipe, X, y, cv=cv, method="predict")

err_df = df.copy()
err_df["pred_RF"] = y_pred_rf

fp_samples = err_df[(err_df["Outcome"] == 0) & (err_df["pred_RF"] == 1)]
fn_samples = err_df[(err_df["Outcome"] == 1) & (err_df["pred_RF"] == 0)]

print("\nنمونه FP:")
print(
    fp_samples[["sample", "Glucose", "BMI", "Insulin", "Age", "Outcome"]]
    .head(5)
    .to_string(index=False)
)

print("\nنمونه FN:")
print(
    fn_samples[["sample", "Glucose", "BMI", "Insulin", "Age", "Outcome"]]
    .head(5)
    .to_string(index=False)
)
# --- استخراج اهمیت ویژگی‌ها و ضرایب مدل‌ها ---
lr_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])
lr_pipe.fit(X, y)
lr_coefs = pd.Series(
    lr_pipe.named_steps["clf"].coef_[0], index=X.columns
)

rf_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
])
rf_pipe.fit(X, y)
rf_imp = pd.Series(
    rf_pipe.named_steps["clf"].feature_importances_, index=X.columns
)

xgb_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    (
        "clf",
        XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            eval_metric="logloss",
            random_state=42,
        ),
    ),
])
xgb_pipe.fit(X, y)
xgb_imp = pd.Series(
    xgb_pipe.named_steps["clf"].feature_importances_, index=X.columns
)

importance_df = pd.DataFrame({
    "LR_Coef": lr_coefs.round(4),
    "RF_Importance": rf_imp.round(4),
    "XGB_Importance": xgb_imp.round(4),
}).sort_values(by="RF_Importance", ascending=False)

print("\n=== اهمیت ویژگی‌ها در مدل‌ها ===")
print(importance_df)