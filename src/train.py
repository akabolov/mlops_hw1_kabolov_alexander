import os
import json
import pickle
import yaml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

def load_params():
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)
    return params["train"]


def load_data(train_path: str, test_path: str):
    train_df = pd.read_csv(train_path)

    test_df = pd.read_csv(test_path)

    target_col = "quality"

    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]

    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]

    print(f"Train: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    print(f"Test: {X_test.shape[0]} samples, {X_test.shape[1]} features")

    return X_train, X_test, y_train, y_test


def create_model(params: dict):
    """Создание модели на основе параметров"""
    model_type = params.get("model_type", "RandomForest")

    if model_type == "RandomForest":
        model = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            random_state=params["random_state"],
            n_jobs=-1
        )
    elif model_type == "LogisticRegression":
        model = LogisticRegression(
            random_state=params["random_state"],
            max_iter=1000
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    print(f"Создана модель: {model_type}")
    return model


def train_model(model, X_train, y_train):
    """Обучение модели"""
    print("Обучение модели...")
    model.fit(X_train, y_train)
    print("Обучение завершено")
    return model


def evaluate_model(model, X_test, y_test):
    """Оценка модели"""
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_score": f1_score(y_test, y_pred, average="weighted", zero_division=0)
    }

    print("Метрики:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
    
    return metrics, y_pred


def plot_confusion_matrix(y_test, y_pred, output_path: str):
    """Построение и сохранение confusion matrix"""
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Confusion matrix сохранена: {output_path}")


def plot_feature_importance(model, feature_names, output_path: str):
    """Построение и сохранение важности признаков"""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]

        plt.figure(figsize=(12, 6))
        plt.title("Feature Importance")
        plt.bar(range(len(importances)), importances[indices])
        plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()

        print(f"Feature importance сохранена: {output_path}")


def save_model(model, output_path: str):
    """Сохранение модели"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "wb") as f:
        pickle.dump(model, f)

    print(f"Модель сохранена: {output_path}")


def save_metrics(metrics: dict, output_path: str):
    """Сохранение метрик в JSON"""
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Метрики сохранены: {output_path}")


def main():
    """Основная функция обучения"""

    # Загрузка параметров
    params = load_params()

    # Настройка MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("wine-quality-prediction")

    # Загрузка данных
    X_train, X_test, y_train, y_test = load_data(
        "data/processed/train.csv",
        "data/processed/test.csv"
    )

    # Начало эксперимента MLflow
    with mlflow.start_run():
        # Логирование параметров
        mlflow.log_param("model_type", params.get("model_type", "RandomForest"))
        mlflow.log_param("n_estimators", params["n_estimators"])
        mlflow.log_param("max_depth", params["max_depth"])
        mlflow.log_param("random_state", params["random_state"])
        mlflow.log_param("train_samples", X_train.shape[0])
        mlflow.log_param("test_samples", X_test.shape[0])
        mlflow.log_param("n_features", X_train.shape[1])

        # Создание и обучение модели
        model = create_model(params)
        model = train_model(model, X_train, y_train)

        # Оценка модели
        metrics, y_pred = evaluate_model(model, X_test, y_test)

        # Логирование метрик
        for name, value in metrics.items():
            mlflow.log_metric(name, value)

        # Создание директории для артефактов
        os.makedirs("artifacts", exist_ok=True)

        # Confusion Matrix
        cm_path = "artifacts/confusion_matrix.png"
        plot_confusion_matrix(y_test, y_pred, cm_path)
        mlflow.log_artifact(cm_path)

        # Feature Importance
        fi_path = "artifacts/feature_importance.png"
        plot_feature_importance(model, X_train.columns.tolist(), fi_path)
        if os.path.exists(fi_path):
            mlflow.log_artifact(fi_path)

        # Сохранение модели
        model_path = "models/model.pkl"
        save_model(model, model_path)
        mlflow.log_artifact(model_path)

        # Логирование модели в MLflow
        mlflow.sklearn.log_model(model, "model")

        # Сохранение метрик в JSON (для DVC)
        save_metrics(metrics, "metrics.json")

        print("\n" + "=" * 50)
        print(f"MLflow Run ID: {mlflow.active_run().info.run_id}")
        print("=" * 50)

    print("\n" + "=" * 50)
    print("ОБУЧЕНИЕ ЗАВЕРШЕНО")
    print("=" * 50)


if __name__ == "__main__":
    main()
