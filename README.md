# 🏥 Breast Cancer Wisconsin (ANN) Prediction System

This repository contains a complete end-to-end Deep Learning project for classifying cell nuclei tumor features as **Malignant** or **Benign** using an Artificial Neural Network (ANN). The model is trained on the classic Breast Cancer Wisconsin dataset and deployed via a premium Streamlit web interface.

---

## 🚀 Features Overview
- **Interactive Prediction Frontend:** Input tumor diagnostic measurements through dynamically-ranged sliders categorized logically for ease of use.
- **Color-Coded Prediction Callouts:** Instant classification feedback (Red for Malignant, Green for Benign) along with confidence level metrics.
- **Model Performance Metrics:** Review validation statistics including Accuracy, Precision, Recall (Sensitivity), and F1-Score.
- **Data Visualizations:** Examine the training curves (Loss and Accuracy), confusion matrix, and permutation feature importances directly in the web app.
- **Reproducible Pipeline:** Fixed random seeds ensure deterministic and reproducible outputs across runs.

---

## 📂 Project Structure
```
Breast-Cancer-Wisconsin-ANN/
├── data/
│   └── breast_cancer.csv      # Dataset containing diagnostic feature columns
├── model/
│   ├── ann_model.keras        # Trained Keras neural network model
│   ├── scaler.pkl             # Fitted StandardScaler instance
│   ├── metrics.json           # Model evaluation statistics
│   └── training_history.png   # Accuracy and Loss learning curves
├── app.py                     # Streamlit web application frontend
├── train.py                   # Script to train and evaluate the ANN
├── predict.py                 # Helper module to predict individual instances
├── preprocessing.py           # Module to load, clean, scale, and split dataset
├── requirements.txt           # List of project python dependencies
├── .gitignore                 # Files/folders to ignore in Git versioning
└── LICENSE                    # MIT License open-source permission file
```

---

## ⚙️ Installation Instructions

1. **Clone or Navigate to the Directory:**
   ```bash
   cd Breast-Cancer-Wisconsin-ANN
   ```

2. **Set up a Virtual Environment (Optional but Recommended):**
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 📈 Usage Guide

### 1. Train the Neural Network
Run `train.py` to preprocess the raw data, scale features, compile and fit the deep learning model (using early stopping), and evaluate on the test set:
```bash
python train.py
```
This produces:
- `model/scaler.pkl`
- `model/ann_model.keras`
- `model/metrics.json`
- `model/training_history.png`

### 2. Launch the Streamlit Web Application
Run `app.py` to start the interactive prediction frontend on a local port:
```bash
streamlit run app.py
```
Open the provided URL (usually `http://localhost:8501`) in your browser to interact with the application.

---

## 🧠 Model Architecture & Settings

The network consists of a feedforward Artificial Neural Network built using TensorFlow/Keras:
- **Input Dimension:** 30 features matching dataset columns.
- **Hidden Layer 1:** 128 neurons, Rectified Linear Unit (ReLU) activation, with 20% Dropout for regularization.
- **Hidden Layer 2:** 64 neurons, Rectified Linear Unit (ReLU) activation, with 20% Dropout.
- **Output Layer:** 1 neuron, Sigmoid activation (outputs probability of malignancy).
- **Optimization:** Adam Optimizer.
- **Loss Function:** Binary Crossentropy.
- **Callbacks:** `EarlyStopping` monitoring validation loss with a patience of 10 epochs.

---

## 📊 Dataset & Results

### Dataset Summary
The Breast Cancer Wisconsin dataset contains cell nuclei measurements computed from a digitized image of a fine needle aspirate (FNA) of a breast mass. It describes characteristics of the cell nuclei present in the image (radius, perimeter, area, texture, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension).

### Model Results (on 20% stratified test split)
- **Test Accuracy:** **99.12%**
- **Precision:** **100.00%** (0 false positives)
- **Recall (Sensitivity):** **97.62%**
- **F1-Score:** **98.80%**

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
