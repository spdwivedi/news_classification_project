import streamlit as st
import pandas as pd
import pickle
import os
import re
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ==========================================
# SYSTEM PATH AND CONFIGURATION
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, 'src')
if src_path not in sys.path:
    sys.path.append(src_path)

from config import MODELS_DIR, RESULTS_DIR

# ==========================================
# PAGE SETTINGS AND STYLING
# ==========================================
st.set_page_config(page_title="News Classifier AI", page_icon="📰", layout="wide")

st.markdown("""
    <style>
        .block-container {padding-top: 2rem;}
        div[data-testid="stMetricValue"] {font-size: 24px;}
    </style>
""", unsafe_allow_html=True)

# ==========================================
# RESOURCE LOADING AND PREPROCESSING
# ==========================================
@st.cache_resource
def load_resources():
    model_path = os.path.join(MODELS_DIR, 'news_classifier.pkl')
    vectorizer_path = os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl')
    try:
        with open(model_path, 'rb') as f: model = pickle.load(f)
        with open(vectorizer_path, 'rb') as f: vectorizer = pickle.load(f)
        return model, vectorizer
    except FileNotFoundError:
        return None, None

def clean_text_ui(text):
    if not isinstance(text, str): return ""
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_title(title)
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
    return fig

# ==========================================
# SIDEBAR AND NAVIGATION
# ==========================================
model, vectorizer = load_resources()

with st.sidebar:
    st.title("📰 News AI")
    app_mode = st.radio("Navigate", ["📊 Model Performance", "🚀 Test on New Data"])
    st.info("Supported Categories:\n\n1. Business\n2. Entertainment\n3. Politics\n4. Sport\n5. Tech")

# ==========================================
# TAB 1: MODEL PERFORMANCE DASHBOARD
# ==========================================
if app_mode == "📊 Model Performance":
    st.title("📊 Model Performance (Training Benchmark)")
    
    metrics_path = os.path.join(RESULTS_DIR, 'metrics.txt')
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            content = f.read()
        
        acc_match = re.search(r"Accuracy: (\d+\.\d+)", content)
        accuracy = float(acc_match.group(1)) if acc_match else 0.0
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Overall Accuracy", f"{accuracy*100:.2f}%", delta="BBC Dataset")
        col2.metric("Total Articles", "2,225")
        col3.metric("Model Type", "Logistic Regression")
        col4.metric("Tokenizer", "TF-IDF (5k features)")
        
        st.divider()
        
        col_L, col_R = st.columns([1, 1])
        with col_L:
            st.subheader("📉 Confusion Matrix (Text)")
            try:
                matrix_text = content.split("Confusion Matrix:")[-1]
                st.text(matrix_text)
            except:
                st.text("Matrix data unavailable")
        with col_R:
            st.subheader("📋 Classification Report")
            try:
                report_text = content.split("Classification Report:")[1].split("Confusion Matrix:")[0]
                st.code(report_text, language='text')
            except:
                st.text("Report data unavailable")
    else:
        st.error("⚠️ Metrics file not found. Please run 'python main.py' first.")

# ==========================================
# TAB 2: INTERACTIVE TESTING AND UPLOADS
# ==========================================
elif app_mode == "🚀 Test on New Data":
    st.title("🚀 Test & Evaluate on New Data")

    input_method = st.radio("Choose Input:", ["Paste Text", "Upload CSV", "Upload JSON"], horizontal=True)

    if input_method == "Paste Text":
        user_input = st.text_area("Paste Article Text:", height=150)
        if st.button("Predict Category", type="primary"):
            if user_input.strip():
                cleaned = clean_text_ui(user_input)
                vec_text = vectorizer.transform([cleaned])
                pred = model.predict(vec_text)[0]
                probs = model.predict_proba(vec_text)[0]
                st.success(f"### Category: **{pred.upper()}**")
                classes = model.classes_
                prob_df = pd.DataFrame({"Category": classes, "Confidence": probs})
                st.bar_chart(prob_df.set_index("Category"))
            else:
                st.warning("Please enter text.")

    elif input_method in ["Upload CSV", "Upload JSON"]:
        uploaded_file = st.file_uploader(f"Upload {input_method.split()[1]} File", type=["csv", "json"])
        if uploaded_file:
            try:
                df = pd.read_csv(uploaded_file) if input_method == "Upload CSV" else pd.read_json(uploaded_file)
                st.write("### 1️⃣ Data Preview")
                st.dataframe(df.head(3))

                col1, col2 = st.columns(2)
                with col1: text_col = st.selectbox("Select Text Column", df.columns)
                with col2: label_col = st.selectbox("Select Ground Truth (Optional)", ["None"] + list(df.columns))

                if st.button("Run Model on File", type="primary"):
                    df['cleaned_text'] = df[text_col].apply(clean_text_ui)
                    features = vectorizer.transform(df['cleaned_text'])
                    predictions = model.predict(features)
                    df['Predicted_Category'] = predictions
                    
                    st.write("### 2️⃣ Predictions")
                    st.dataframe(df[[text_col, 'Predicted_Category']].head(10))
                    
                    if label_col != "None":
                        st.divider()
                        st.write("### 3️⃣ Performance on Uploaded Data")
                        y_true, y_pred = df[label_col].astype(str), df['Predicted_Category'].astype(str)
                        st.metric("Batch Accuracy", f"{accuracy_score(y_true, y_pred)*100:.2f}%")
                        c1, c2 = st.columns(2)
                        with c1:
                            st.pyplot(plot_confusion_matrix(y_true, y_pred))
                        with c2:
                            st.dataframe(pd.DataFrame(classification_report(y_true, y_pred, output_dict=True)).transpose())

                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button("Download Full Results", csv, "predictions.csv", "text/csv")
            except Exception as e:
                st.error(f"Error processing file: {e}")