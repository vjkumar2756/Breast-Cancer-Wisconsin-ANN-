import os
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf


class BreastCancerPredictor:
    def __init__(self, model_path="model/ann_model.keras", scaler_path="model/scaler.pkl"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}. Run train.py first.")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler file not found at {scaler_path}. Run train.py first.")

        self.model = tf.keras.models.load_model(model_path)

        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

    def predict_instance(self, features):
        features = np.array(features)
        if features.shape == (30,):
            features = features.reshape(1, -1)
        elif features.shape != (1, 30):
            raise ValueError(f"Input features shape must be (30,) or (1, 30), got {features.shape}")

        if hasattr(self.scaler, "feature_names_in_"):
            features_df = pd.DataFrame(features, columns=self.scaler.feature_names_in_)
            scaled_features = self.scaler.transform(features_df)
        else:
            scaled_features = self.scaler.transform(features)

        prob = self.model.predict(scaled_features, verbose=0)[0][0]
        class_label = "Malignant" if prob > 0.5 else "Benign"

        return float(prob), class_label


if __name__ == "__main__":
    predictor = BreastCancerPredictor()
    dummy_input = [0.0] * 30
    prob, label = predictor.predict_instance(dummy_input)
    print(f"Dummy Test - Malignancy Probability: {prob:.4f} | Class: {label}")
