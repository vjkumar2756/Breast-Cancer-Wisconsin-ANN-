import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from preprocessing import preprocess_data

np.random.seed(42)
tf.random.set_seed(42)


def train_model(data_path="data/breast_cancer.csv", model_dir="model", epochs=100, batch_size=16):
    X_train, X_test, y_train, y_test = preprocess_data(filepath=data_path, scaler_dir=model_dir)

    feature_count = X_train.shape[1]
    print(f"Number of input features: {feature_count}")

    model = Sequential([
        Dense(128, activation="relu", input_shape=(feature_count,)),
        Dropout(0.2),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(1, activation="sigmoid")
    ])

    print(model.summary())

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        verbose=1
    )

    print("Starting model training...")
    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        callbacks=[early_stopping],
        verbose=1
    )

    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    model_path = os.path.join(model_dir, "ann_model.keras")
    model.save(model_path)
    print(f"ANN Model saved successfully to: {model_path}")

    final_train_loss = history.history["loss"][-1]
    final_train_acc = history.history["accuracy"][-1]
    final_val_loss = history.history["val_loss"][-1]
    final_val_acc = history.history["val_accuracy"][-1]

    print("\nTraining Metrics:")
    print(f"Train Loss: {final_train_loss:.4f} | Train Accuracy: {final_train_acc:.4f}")
    print(f"Val Loss:   {final_val_loss:.4f} | Val Accuracy:   {final_val_acc:.4f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(history.history["accuracy"], label="Train Accuracy", color="blue")
    ax1.plot(history.history["val_accuracy"], label="Validation Accuracy", color="orange")
    ax1.set_title("Model Accuracy Curve")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(history.history["loss"], label="Train Loss", color="blue")
    ax2.plot(history.history["val_loss"], label="Validation Loss", color="orange")
    ax2.set_title("Model Loss Curve")
    ax2.set_xlabel("Epochs")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True)

    plot_path = os.path.join(model_dir, "training_history.png")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"Training history plot saved to: {plot_path}")

    print("\nEvaluating model on test set...")
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

    y_pred_prob = model.predict(X_test)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()

    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"Test Loss: {loss:.4f} | Test Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1-Score: {f1:.4f}")

    print("Computing permutation feature importance...")
    df_cols = pd.read_csv(data_path).drop(columns=["id", "Unnamed: 32", "diagnosis"], errors="ignore").columns.tolist()

    baseline_acc = accuracy_score(y_test, y_pred)
    importances = []

    for col_idx in range(X_test.shape[1]):
        X_test_shuffled = X_test.copy()
        np.random.shuffle(X_test_shuffled[:, col_idx])
        shuffled_preds = (model.predict(X_test_shuffled) > 0.5).astype(int).flatten()
        shuffled_acc = accuracy_score(y_test, shuffled_preds)
        importances.append(baseline_acc - shuffled_acc)

    feature_importance = {name: float(imp) for name, imp in zip(df_cols, importances)}
    feature_importance = dict(sorted(feature_importance.items(), key=lambda item: item[1], reverse=True))

    metrics = {
        "test_accuracy": float(accuracy),
        "test_loss": float(loss),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist(),
        "feature_importance": feature_importance
    }

    metrics_path = os.path.join(model_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"Model evaluation metrics saved to: {metrics_path}")


if __name__ == "__main__":
    train_model()
