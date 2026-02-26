import os
import warnings
import sys
import logging
from urllib.parse import urlparse

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import (
    ElasticNet, LinearRegression, LogisticRegression,
    Ridge, Lasso
)
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier
)
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import mlflow
import mlflow.sklearn


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# =============================
# DIRECTORIES FOR ARTIFACTS
# =============================
ARTIFACTS_DIR = "artifacts"
os.makedirs(ARTIFACTS_DIR, exist_ok=True)


def eval_metrics(actual, pred):
    """Evaluate regression metrics."""
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


def eval_classification_metrics(actual, pred):
    """Evaluate classification metrics."""
    acc = accuracy_score(actual, pred)
    prec = precision_score(actual, pred, average="weighted", zero_division=0)
    rec = recall_score(actual, pred, average="weighted", zero_division=0)
    f1 = f1_score(actual, pred, average="weighted", zero_division=0)
    return acc, prec, rec, f1


def plot_feature_importance(model, feature_names, model_name):
    """Plot and save feature importance for tree-based models."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]

        plt.figure(figsize=(10, 6))
        plt.title(f"Feature Importance - {model_name}")
        plt.bar(range(len(importances)), importances[indices], align="center", color="teal")
        plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha="right")
        plt.ylabel("Importance")
        plt.tight_layout()

        path = os.path.join(ARTIFACTS_DIR, f"{model_name}_feature_importance.png")
        plt.savefig(path, dpi=150)
        plt.close()
        return path
    return None


def plot_actual_vs_predicted(actual, predicted, model_name):
    """Plot actual vs predicted values."""
    plt.figure(figsize=(8, 6))
    plt.scatter(actual, predicted, alpha=0.5, color="steelblue", edgecolors="k", s=40)
    plt.plot([actual.min(), actual.max()], [actual.min(), actual.max()], "r--", lw=2, label="Ideal")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(f"Actual vs Predicted - {model_name}")
    plt.legend()
    plt.tight_layout()

    path = os.path.join(ARTIFACTS_DIR, f"{model_name}_actual_vs_pred.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_residuals(actual, predicted, model_name):
    """Plot residual distribution."""
    residuals = actual - predicted
    plt.figure(figsize=(8, 6))
    plt.hist(residuals, bins=30, color="coral", edgecolor="black", alpha=0.7)
    plt.axvline(x=0, color="black", linestyle="--", lw=1.5)
    plt.xlabel("Residual")
    plt.ylabel("Frequency")
    plt.title(f"Residual Distribution - {model_name}")
    plt.tight_layout()

    path = os.path.join(ARTIFACTS_DIR, f"{model_name}_residuals.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_confusion_matrix(actual, predicted, model_name):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(actual, predicted)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()

    path = os.path.join(ARTIFACTS_DIR, f"{model_name}_confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_comparison_table(results, title, filename):
    """Plot a comparison bar chart for all models."""
    df = pd.DataFrame(results)
    df.set_index("Model", inplace=True)

    fig, axes = plt.subplots(1, len(df.columns), figsize=(5 * len(df.columns), 6))
    if len(df.columns) == 1:
        axes = [axes]

    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]
    for i, col in enumerate(df.columns):
        color = colors[i % len(colors)]
        df[col].plot(kind="barh", ax=axes[i], color=color, edgecolor="black")
        axes[i].set_title(col, fontsize=13, fontweight="bold")
        axes[i].set_xlabel(col)
        for j, v in enumerate(df[col]):
            axes[i].text(v + 0.001, j, f"{v:.4f}", va="center", fontsize=9)

    fig.suptitle(title, fontsize=15, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(ARTIFACTS_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    return path


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(40)

    # =============================
    # LOAD DATA
    # =============================
    csv_url = "https://raw.githubusercontent.com/mlflow/mlflow/master/tests/datasets/winequality-red.csv"

    logger.info("Downloading wine quality dataset...")
    try:
        data = pd.read_csv(csv_url, sep=";")
        logger.info(f"Dataset loaded: {data.shape[0]} rows, {data.shape[1]} columns")
    except Exception as e:
        logger.exception("Error downloading dataset: %s", e)
        sys.exit(1)

    # =============================
    # DATA EXPLORATION
    # =============================
    print("\n" + "=" * 60)
    print("📊 DATASET OVERVIEW")
    print("=" * 60)
    print(f"Shape: {data.shape}")
    print(f"\nTarget Distribution:\n{data['quality'].value_counts().sort_index()}")
    print(f"\nBasic Statistics:\n{data.describe().round(2)}")

    # =============================
    # TRAIN/TEST SPLIT
    # =============================
    train, test = train_test_split(data, test_size=0.25, random_state=42)

    train_x = train.drop(["quality"], axis=1)
    test_x = test.drop(["quality"], axis=1)
    train_y = train["quality"]
    test_y = test["quality"]

    feature_names = list(train_x.columns)

    # =============================
    # MLFLOW SETUP - Local Tracking
    # =============================
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Wine-Quality-Experiment")

    tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme
    logger.info(f"MLflow tracking URI: {mlflow.get_tracking_uri()}")

    # =============================
    # REGRESSION MODELS
    # =============================
    regression_models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0, random_state=42),
        "Lasso": Lasso(alpha=0.1, random_state=42),
        "ElasticNet": ElasticNet(alpha=0.5, l1_ratio=0.5, random_state=42),
        "RandomForest": RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=150, max_depth=5, learning_rate=0.1, random_state=42),
        "DecisionTree": DecisionTreeRegressor(max_depth=8, random_state=42),
        "SVR": SVR(kernel="rbf", C=1.0, epsilon=0.1),
        "KNN": KNeighborsRegressor(n_neighbors=7),
    }

    regression_results = []

    print("\n" + "=" * 60)
    print("🔬 REGRESSION MODELS")
    print("=" * 60)

    for model_name, model in regression_models.items():
        with mlflow.start_run(run_name=model_name):
            # Train
            model.fit(train_x, train_y)
            preds = model.predict(test_x)

            # Evaluate
            rmse, mae, r2 = eval_metrics(test_y, preds)

            # Cross-validation
            cv_scores = cross_val_score(model, train_x, train_y, cv=5, scoring="r2")
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()

            print(f"\n📌 {model_name}")
            print(f"   RMSE: {rmse:.4f} | MAE: {mae:.4f} | R²: {r2:.4f}")
            print(f"   CV R² (5-fold): {cv_mean:.4f} ± {cv_std:.4f}")

            # Log params
            mlflow.log_param("model", model_name)
            mlflow.log_param("test_size", 0.25)

            # Log model-specific hyperparameters
            params = model.get_params()
            for key, val in params.items():
                try:
                    mlflow.log_param(key, val)
                except Exception:
                    pass

            # Log metrics
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("r2", r2)
            mlflow.log_metric("cv_r2_mean", cv_mean)
            mlflow.log_metric("cv_r2_std", cv_std)

            # Log artifacts (plots)
            pred_plot = plot_actual_vs_predicted(test_y, preds, model_name)
            mlflow.log_artifact(pred_plot)

            residual_plot = plot_residuals(test_y, preds, model_name)
            mlflow.log_artifact(residual_plot)

            fi_plot = plot_feature_importance(model, feature_names, model_name)
            if fi_plot:
                mlflow.log_artifact(fi_plot)

            # Log model
            mlflow.sklearn.log_model(model, "model")

            regression_results.append({
                "Model": model_name,
                "RMSE": round(rmse, 4),
                "MAE": round(mae, 4),
                "R²": round(r2, 4),
                "CV_R²": round(cv_mean, 4),
            })

    # =============================
    # CLASSIFICATION MODELS
    # =============================
    train_y_class = (train_y >= 6).astype(int)
    test_y_class = (test_y >= 6).astype(int)

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_x)
    test_scaled = scaler.transform(test_x)

    classification_models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForestClassifier": RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42),
        "GradientBoostingClassifier": GradientBoostingClassifier(n_estimators=150, max_depth=5, learning_rate=0.1, random_state=42),
        "DecisionTreeClassifier": DecisionTreeClassifier(max_depth=8, random_state=42),
        "SVC": SVC(kernel="rbf", C=1.0, random_state=42),
        "KNNClassifier": KNeighborsClassifier(n_neighbors=7),
    }

    classification_results = []

    print("\n" + "=" * 60)
    print("🎯 CLASSIFICATION MODELS (quality >= 6 → Good)")
    print("=" * 60)

    for model_name, model in classification_models.items():
        with mlflow.start_run(run_name=f"Clf_{model_name}"):
            # Train
            model.fit(train_scaled, train_y_class)
            preds = model.predict(test_scaled)

            # Evaluate
            acc, prec, rec, f1 = eval_classification_metrics(test_y_class, preds)

            # Cross-validation
            cv_scores = cross_val_score(model, train_scaled, train_y_class, cv=5, scoring="accuracy")
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()

            print(f"\n📌 {model_name}")
            print(f"   Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
            print(f"   CV Accuracy (5-fold): {cv_mean:.4f} ± {cv_std:.4f}")
            print(f"\n   Classification Report:\n{classification_report(test_y_class, preds, target_names=['Bad (< 6)', 'Good (>= 6)'])}")

            # Log params
            mlflow.log_param("model", model_name)
            mlflow.log_param("scaling", "StandardScaler")

            params = model.get_params()
            for key, val in params.items():
                try:
                    mlflow.log_param(key, val)
                except Exception:
                    pass

            # Log metrics
            mlflow.log_metric("accuracy", acc)
            mlflow.log_metric("precision", prec)
            mlflow.log_metric("recall", rec)
            mlflow.log_metric("f1_score", f1)
            mlflow.log_metric("cv_accuracy_mean", cv_mean)
            mlflow.log_metric("cv_accuracy_std", cv_std)

            # Log confusion matrix plot
            cm_plot = plot_confusion_matrix(test_y_class, preds, model_name)
            mlflow.log_artifact(cm_plot)

            # Log model
            mlflow.sklearn.log_model(model, "model")

            classification_results.append({
                "Model": model_name,
                "Accuracy": round(acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1": round(f1, 4),
                "CV_Acc": round(cv_mean, 4),
            })

    # =============================
    # PCA + Linear Regression
    # =============================
    print("\n" + "=" * 60)
    print("🧩 PCA + LINEAR REGRESSION")
    print("=" * 60)

    with mlflow.start_run(run_name="PCA_LinearRegression"):
        pca_scaler = StandardScaler()
        train_pca_scaled = pca_scaler.fit_transform(train_x)
        test_pca_scaled = pca_scaler.transform(test_x)

        n_components = 5
        pca = PCA(n_components=n_components)
        train_pca = pca.fit_transform(train_pca_scaled)
        test_pca = pca.transform(test_pca_scaled)

        pca_model = LinearRegression()
        pca_model.fit(train_pca, train_y)
        preds = pca_model.predict(test_pca)

        rmse, mae, r2 = eval_metrics(test_y, preds)
        explained_var = sum(pca.explained_variance_ratio_)

        print(f"\n   RMSE: {rmse:.4f} | MAE: {mae:.4f} | R²: {r2:.4f}")
        print(f"   Explained Variance ({n_components} components): {explained_var:.4f}")

        mlflow.log_param("model", "PCA_LinearRegression")
        mlflow.log_param("n_components", n_components)
        mlflow.log_param("explained_variance_ratio", round(explained_var, 4))
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)

        # PCA explained variance plot
        plt.figure(figsize=(8, 5))
        plt.bar(range(1, n_components + 1), pca.explained_variance_ratio_, color="mediumpurple", edgecolor="black")
        plt.xlabel("Principal Component")
        plt.ylabel("Explained Variance Ratio")
        plt.title("PCA - Explained Variance per Component")
        plt.tight_layout()
        pca_plot_path = os.path.join(ARTIFACTS_DIR, "PCA_explained_variance.png")
        plt.savefig(pca_plot_path, dpi=150)
        plt.close()
        mlflow.log_artifact(pca_plot_path)

        pred_plot = plot_actual_vs_predicted(test_y, preds, "PCA_LinearRegression")
        mlflow.log_artifact(pred_plot)

        mlflow.sklearn.log_model(pca_model, "model")

        regression_results.append({
            "Model": "PCA_LinearRegression",
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4),
            "R²": round(r2, 4),
            "CV_R²": None,
        })

    # =============================
    # SUMMARY COMPARISON
    # =============================
    print("\n" + "=" * 60)
    print("📋 REGRESSION RESULTS SUMMARY")
    print("=" * 60)
    reg_df = pd.DataFrame(regression_results)
    print(reg_df.to_string(index=False))

    print("\n" + "=" * 60)
    print("📋 CLASSIFICATION RESULTS SUMMARY")
    print("=" * 60)
    clf_df = pd.DataFrame(classification_results)
    print(clf_df.to_string(index=False))

    # Best models
    best_reg = reg_df.loc[reg_df["R²"].idxmax()]
    best_clf = clf_df.loc[clf_df["Accuracy"].idxmax()]

    print("\n" + "=" * 60)
    print("🏆 BEST MODELS")
    print("=" * 60)
    print(f"   Best Regression:     {best_reg['Model']} (R² = {best_reg['R²']})")
    print(f"   Best Classification: {best_clf['Model']} (Accuracy = {best_clf['Accuracy']})")

    # Save comparison plots
    plot_comparison_table(regression_results, "Regression Model Comparison", "regression_comparison.png")
    plot_comparison_table(classification_results, "Classification Model Comparison", "classification_comparison.png")

    # Save summary to CSV
    reg_df.to_csv(os.path.join(ARTIFACTS_DIR, "regression_results.csv"), index=False)
    clf_df.to_csv(os.path.join(ARTIFACTS_DIR, "classification_results.csv"), index=False)

    print(f"\n✅ All artifacts saved to '{ARTIFACTS_DIR}/' directory")
    print(f"✅ MLflow experiments logged. Run 'mlflow ui --backend-store-uri sqlite:///mlflow.db' to visualize.")
    print("\n🎉 Pipeline complete!")
