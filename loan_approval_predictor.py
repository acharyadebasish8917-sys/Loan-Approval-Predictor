"""
Loan Approval Predictor
-------------------------
Predicts whether a loan application should be approved based on applicant
income, credit history, employment, and loan details.

Handles class imbalance with class_weight='balanced'.
Models compared: Logistic Regression, Random Forest, Gradient Boosting.
Evaluation: Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix.

Usage:
    python loan_approval_predictor.py
Outputs:
    - loan_data.csv
    - confusion_matrices.png
    - roc_curves.png
    - feature_importance.png
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


# ---------------------------------------------------------------------
# 1. Data generation / loading
# ---------------------------------------------------------------------
def generate_loan_data(n=2000):
    """
    Synthetic loan application dataset modeled after common structures
    (similar in spirit to the classic Kaggle 'Loan Prediction' dataset).
    Replace with pd.read_csv("your_real_data.csv") if you have real data.
    Deliberately includes some missing values to require imputation.
    """
    df = pd.DataFrame({
        "applicant_income": np.round(np.random.gamma(shape=5, scale=1200, size=n), 2),
        "coapplicant_income": np.round(np.random.gamma(shape=2, scale=800, size=n), 2),
        "loan_amount": np.round(np.random.gamma(shape=4, scale=35, size=n), 2),
        "loan_term_months": np.random.choice([120, 180, 240, 300, 360], n),
        "credit_history": np.random.choice([1, 0], n, p=[0.8, 0.2]),  # 1 = good history
        "education": np.random.choice(["Graduate", "Not Graduate"], n, p=[0.7, 0.3]),
        "self_employed": np.random.choice(["Yes", "No"], n, p=[0.15, 0.85]),
        "property_area": np.random.choice(["Urban", "Semiurban", "Rural"], n),
        "dependents": np.random.choice(["0", "1", "2", "3+"], n, p=[0.55, 0.2, 0.15, 0.1]),
        "married": np.random.choice(["Yes", "No"], n, p=[0.65, 0.35]),
    })

    # Introduce some missing values (realistic messiness)
    for col in ["loan_amount", "credit_history", "self_employed", "dependents"]:
        mask = np.random.rand(n) < 0.05
        df.loc[mask, col] = np.nan

    # Approval logic (with noise) - drives the target so the problem is learnable.
    # debt_to_income is annualized: loan_amount is in thousands (like the classic
    # Kaggle "Loan Prediction" dataset), so *1000 converts it to dollars, and total
    # income is monthly, so *12 annualizes it before comparing the two.
    total_income = df["applicant_income"].fillna(0) + df["coapplicant_income"].fillna(0)
    debt_to_income = (
        df["loan_amount"].fillna(df["loan_amount"].median()) * 1000 / (total_income * 12 + 1)
    )

    score = (
        1.2
        + 1.8 * df["credit_history"].fillna(0)
        - 1.2 * debt_to_income
        + 0.00002 * total_income
        + df["education"].eq("Graduate").astype(int) * 0.4
        - df["self_employed"].eq("Yes").astype(int) * 0.2
        + np.random.normal(0, 0.8, n)
    )
    approval_prob = 1 / (1 + np.exp(-score))
    df["loan_status"] = (approval_prob > 0.5).astype(int)  # 1 = approved, 0 = rejected

    return df


# ---------------------------------------------------------------------
# 2. Train / evaluate
# ---------------------------------------------------------------------
def main():
    df = generate_loan_data()
    df.to_csv("loan_data.csv", index=False)
    print(f"Dataset shape: {df.shape}")
    print(f"Approval rate: {df['loan_status'].mean():.2%}")
    print(f"Missing values per column:\n{df.isnull().sum()[df.isnull().sum() > 0]}\n")

    target_col = "loan_status"
    num_cols = ["applicant_income", "coapplicant_income", "loan_amount",
                "loan_term_months", "credit_history"]
    cat_cols = ["education", "self_employed", "property_area", "dependents", "married"]

    X = df[num_cols + cat_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols),
    ])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced",
                                                    random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                  random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=300, max_depth=3,
                                                          random_state=RANDOM_STATE),
    }

    results, roc_data, cms = {}, {}, {}

    for name, model in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]

        results[name] = {
            "Accuracy": accuracy_score(y_test, preds),
            "Precision": precision_score(y_test, preds),
            "Recall": recall_score(y_test, preds),
            "F1": f1_score(y_test, preds),
            "ROC-AUC": roc_auc_score(y_test, probs),
        }
        roc_data[name] = roc_curve(y_test, probs)
        cms[name] = confusion_matrix(y_test, preds)

        print(f"\n{name}")
        for metric, val in results[name].items():
            print(f"  {metric}: {val:.3f}")
        print(classification_report(y_test, preds, target_names=["Rejected", "Approved"]))

    best_model_name = max(results, key=lambda k: results[k]["F1"])
    print(f"\nBest model by F1 score: {best_model_name}")

    # Plots
    fig, axes = plt.subplots(1, len(models), figsize=(15, 4))
    for ax, (name, cm) in zip(axes, cms.items()):
        ax.imshow(cm, cmap="Blues")
        ax.set_title(name, fontsize=10)
        labels = ["Rejected", "Approved"]
        ax.set_xticks([0, 1]); ax.set_xticklabels(labels, rotation=45)
        ax.set_yticks([0, 1]); ax.set_yticklabels(labels)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig("confusion_matrices.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 6))
    for name, (fpr, tpr, _) in roc_data.items():
        plt.plot(fpr, tpr, label=f"{name} (AUC={results[name]['ROC-AUC']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Chance")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curves"); plt.legend()
    plt.tight_layout()
    plt.savefig("roc_curves.png", dpi=150)
    plt.close()

    rf_pipe = Pipeline([("prep", preprocessor), ("clf", models["Random Forest"])])
    rf_pipe.fit(X_train, y_train)
    feature_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    importances = rf_pipe.named_steps["clf"].feature_importances_
    imp_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    imp_df = imp_df.sort_values("importance", ascending=False).head(12)

    plt.figure(figsize=(9, 6))
    plt.barh(imp_df["feature"][::-1], imp_df["importance"][::-1])
    plt.xlabel("Importance"); plt.title("Top Features (Random Forest)")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.close()

    print("\nSaved: loan_data.csv, confusion_matrices.png, roc_curves.png, feature_importance.png")


if __name__ == "__main__":
    main()
