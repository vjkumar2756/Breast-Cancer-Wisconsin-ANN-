import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="Breast Cancer Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main-title {
        font-size: 2.5rem;
        color: #2E4057;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 700;
    }
    .malignant-card {
        background-color: #FFF3CD;
        border: 2px solid #FFC107;
        color: #856404;
        border-radius: 8px;
        padding: 1.5rem;
        margin-top: 1rem;
    }
    .benign-card {
        background-color: #D4EDDA;
        border: 2px solid #28A745;
        color: #155724;
        border-radius: 8px;
        padding: 1.5rem;
        margin-top: 1rem;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data_stats(filepath="data/breast_cancer.csv"):
    if os.path.exists(filepath):
        df = pd.read_csv(filepath)
        df_features = df.drop(columns=["id", "Unnamed: 32", "diagnosis"], errors="ignore")
        stats = {}
        for col in df_features.columns:
            stats[col] = (float(df_features[col].min()), float(df_features[col].max()), float(df_features[col].mean()))
        return stats
    return None


def get_step_size(f_min, f_max):
    diff = f_max - f_min
    if diff < 0.1:
        return 0.0001
    elif diff < 1.0:
        return 0.001
    elif diff < 10.0:
        return 0.01
    elif diff < 100.0:
        return 0.1
    else:
        return 1.0


@st.cache_resource
def get_predictor():
    try:
        from predict import BreastCancerPredictor
        return BreastCancerPredictor()
    except Exception:
        return None


stats = load_data_stats()
predictor = get_predictor()

st.markdown("<h1 class='main-title'>🏥 Breast Cancer Prediction System</h1>", unsafe_allow_html=True)

with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/breast-cancer.png", width=96)
    st.markdown("### 📋 Instructions")
    st.info("""
    1. Select the **📊 Make Prediction** tab.
    2. Adjust the sliders for the tumor features.
    3. Click **Predict Diagnosis** to view results.
    4. Go to **📈 Model Performance** to view metrics and charts.
    """)

    st.markdown("### ⚙️ Model Information")
    st.write("**Algorithm:** Deep Artificial Neural Network (ANN)")
    st.write("**Architecture:** Input (30) ➔ Dense (128) ➔ Dropout (0.2) ➔ Dense (64) ➔ Dropout (0.2) ➔ Sigmoid (1)")
    st.write("**Optimizer:** Adam | **Loss:** Binary Crossentropy")
    st.write("**Early Stopping:** Active (patience = 10)")

    st.markdown("### 🩺 Feature Reference")
    st.markdown("""
    - **Mean:** Average value for the cell nuclei.
    - **SE:** Standard error of the measurements.
    - **Worst:** Maximum (largest) value of the feature.
    - **Includes:** radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension.
    """)

if predictor is None:
    st.warning("🚨 Model files not found. Run `python train.py` first.")
else:
    tab1, tab2 = st.tabs(["📊 Make Prediction", "📈 Model Performance"])

    with tab1:
        st.write("Enter the tumor diagnostic measurements below to estimate malignancy.")

        feature_names = list(stats.keys()) if stats else []
        input_data = {}

        mean_features = [f for f in feature_names if f.endswith("_mean")]
        se_features = [f for f in feature_names if f.endswith("_se")]
        worst_features = [f for f in feature_names if f.endswith("_worst")]

        with st.expander("🔬 Mean Features (Cell Nuclei Averages)", expanded=True):
            col1, col2 = st.columns(2)
            for i, feat in enumerate(mean_features):
                col = col1 if i % 2 == 0 else col2
                f_min, f_max, f_mean = stats[feat] if stats else (0.0, 100.0, 10.0)
                val = col.slider(
                    label=feat.replace("_mean", "").replace("_", " ").title(),
                    min_value=f_min, max_value=f_max, value=f_mean,
                    step=get_step_size(f_min, f_max), format="%.4f"
                )
                input_data[feat] = val

        with st.expander("📐 Standard Error Features (Measurement Variation)", expanded=False):
            col1, col2 = st.columns(2)
            for i, feat in enumerate(se_features):
                col = col1 if i % 2 == 0 else col2
                f_min, f_max, f_mean = stats[feat] if stats else (0.0, 10.0, 1.0)
                val = col.slider(
                    label=feat.replace("_se", "").replace("_", " ").title() + " SE",
                    min_value=f_min, max_value=f_max, value=f_mean,
                    step=get_step_size(f_min, f_max), format="%.4f"
                )
                input_data[feat] = val

        with st.expander("🚩 Worst Features (Cell Nuclei Max Values)", expanded=False):
            col1, col2 = st.columns(2)
            for i, feat in enumerate(worst_features):
                col = col1 if i % 2 == 0 else col2
                f_min, f_max, f_mean = stats[feat] if stats else (0.0, 200.0, 20.0)
                val = col.slider(
                    label=feat.replace("_worst", "").replace("_", " ").title() + " Worst",
                    min_value=f_min, max_value=f_max, value=f_mean,
                    step=get_step_size(f_min, f_max), format="%.4f"
                )
                input_data[feat] = val

        st.markdown("---")

        if st.button("Predict Diagnosis", type="primary", use_container_width=True):
            ordered_features = [input_data[f] for f in feature_names]
            with st.spinner("Running neural network prediction..."):
                try:
                    prob, pred_class = predictor.predict_instance(ordered_features)
                    st.write("### Prediction Result")

                    if pred_class == "Malignant":
                        confidence = prob * 100
                        st.markdown(f"""
                            <div class="malignant-card">
                                <h3>🚨 Malignant (Cancerous)</h3>
                                <p>The model predicts with <b>{confidence:.2f}%</b> confidence that the measurements indicate a malignant tumor.</p>
                                <p><b>Recommendation:</b> Please consult a medical professional immediately.</p>
                            </div>
                        """, unsafe_allow_html=True)
                        st.progress(prob)
                    else:
                        confidence = (1 - prob) * 100
                        st.markdown(f"""
                            <div class="benign-card">
                                <h3>✅ Benign (Non-Cancerous)</h3>
                                <p>The model predicts with <b>{confidence:.2f}%</b> confidence that the measurements indicate a benign tumor.</p>
                                <p><b>Recommendation:</b> Maintain regular screenings with your healthcare provider.</p>
                            </div>
                        """, unsafe_allow_html=True)
                        st.progress(prob)
                except Exception as e:
                    st.error(f"Error during prediction: {e}")

    with tab2:
        st.write("Model performance metrics on the test set (20% split) and training history visualizations.")

        metrics_file = "model/metrics.json"
        if not os.path.exists(metrics_file):
            st.info("Metrics not found. Train the model using `python train.py` first.")
        else:
            with open(metrics_file, "r") as f:
                metrics_data = json.load(f)

            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            m_col1.metric("Test Accuracy", f"{metrics_data['test_accuracy']*100:.2f}%")
            m_col2.metric("Precision", f"{metrics_data['precision']*100:.2f}%")
            m_col3.metric("Recall (Sensitivity)", f"{metrics_data['recall']*100:.2f}%")
            m_col4.metric("F1-Score", f"{metrics_data['f1_score']*100:.2f}%")

            st.markdown("---")

            fig_col1, fig_col2 = st.columns(2)

            with fig_col1:
                st.write("#### 🎯 Confusion Matrix")
                cm = np.array(metrics_data["confusion_matrix"])
                fig, ax = plt.subplots(figsize=(5, 4))
                sns.heatmap(
                    cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Benign", "Malignant"],
                    yticklabels=["Benign", "Malignant"],
                    ax=ax, cbar=False
                )
                ax.set_ylabel("Actual Label")
                ax.set_xlabel("Predicted Label")
                ax.set_title("Confusion Matrix Heatmap")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with fig_col2:
                st.write("#### 🏆 Feature Importance")
                feat_imp = metrics_data["feature_importance"]
                top_features = list(feat_imp.keys())[:10]
                top_importances = list(feat_imp.values())[:10]

                fig, ax = plt.subplots(figsize=(6, 4))
                y_pos = np.arange(len(top_features))
                ax.barh(y_pos, top_importances, align='center', color='skyblue')
                ax.set_yticks(y_pos)
                ax.set_yticklabels([f.replace("_", " ").title() for f in top_features])
                ax.invert_yaxis()
                ax.set_xlabel('Drop in Accuracy (Permutation)')
                ax.set_title('Top 10 Feature Importances')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            st.markdown("---")
            st.write("#### 📈 Training History (Loss and Accuracy Curves)")
            history_img = "model/training_history.png"
            if os.path.exists(history_img):
                st.image(history_img, caption="Accuracy and Loss Training Curves", width="stretch")
            else:
                st.write("Training history plot not found.")
