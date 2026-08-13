import zipfile
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

def main():
    # ---------------------------------------------------------
    # Step 1: Load Data directly from the ZIP file
    # ---------------------------------------------------------
    zip_file = "statlog+german+credit+data.zip"
    data_file = "german.data-numeric"

    print("Loading dataset from zip archive...")
    try:
        with zipfile.ZipFile(zip_file, 'r') as z:
            with z.open(data_file) as f:
                df = pd.read_csv(f, sep=r'\s+', header=None)
    except FileNotFoundError:
        print(f"Error: Could not find '{zip_file}' in the current directory.")
        return

    # Separate features (X) and target label (y)
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    # Dataset labels: 1 = Good credit, 2 = Bad credit
    # Converting to standard binary format: 0 = Good (Low Risk), 1 = Bad (High Risk)
    y = y.map({1: 0, 2: 1})

    # ---------------------------------------------------------
    # Step 2: Data Splitting & Preprocessing
    # ---------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Feature Scaling for Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ---------------------------------------------------------
    # Step 3: Model 1 - Logistic Regression (Baseline)
    # ---------------------------------------------------------
    print("\nTraining Logistic Regression Model...")
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train_scaled, y_train)

    y_pred_lr = lr_model.predict(X_test_scaled)
    y_prob_lr = lr_model.predict_proba(X_test_scaled)[:, 1]

    print("\n--- Logistic Regression Results ---")
    print("Accuracy:", round(accuracy_score(y_test, y_pred_lr), 4))
    print("ROC-AUC Score:", round(roc_auc_score(y_test, y_prob_lr), 4))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_lr))
    print("\nClassification Report:\n", classification_report(y_test, y_pred_lr))

    # ---------------------------------------------------------
    # Step 4: Model 2 - Random Forest Classifier
    # ---------------------------------------------------------
    print("\nTraining Random Forest Model...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)

    y_pred_rf = rf_model.predict(X_test)
    y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

    print("\n--- Random Forest Results ---")
    print("Accuracy:", round(accuracy_score(y_test, y_pred_rf), 4))
    print("ROC-AUC Score:", round(roc_auc_score(y_test, y_prob_rf), 4))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))
    print("\nClassification Report:\n", classification_report(y_test, y_pred_rf))

    # ---------------------------------------------------------
    # Step 5: Feature Importance Analysis
    # ---------------------------------------------------------
    importances = rf_model.feature_importances_
    top_indices = np.argsort(importances)[::-1][:5]

    print("\n--- Top 5 Important Features for Risk Decisioning ---")
    for rank, idx in enumerate(top_indices, 1):
        print(f"Rank {rank}: Feature {idx + 1} (Importance: {importances[idx]:.4f})")

if __name__ == "__main__":
    main()