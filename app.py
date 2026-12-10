import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)

st.set_page_config(
    page_title="DoS Detection System",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR,
    "NSL_KDD_Train.txt"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

os.makedirs(MODEL_DIR, exist_ok=True)

features = [
    "duration",
    "src_bytes",
    "dst_bytes",
    "count",
    "srv_count",
    "same_srv_rate",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_serror_rate"
]

@st.cache_resource
def load_and_train():

    column_names = [
        "duration","protocol_type","service","flag","src_bytes","dst_bytes","land",
        "wrong_fragment","urgent","hot","num_failed_logins","logged_in","num_compromised",
        "root_shell","su_attempted","num_root","num_file_creations","num_shells",
        "num_access_files","num_outbound_cmds","is_host_login","is_guest_login",
        "count","srv_count","serror_rate","srv_serror_rate","rerror_rate",
        "srv_rerror_rate","same_srv_rate","diff_srv_rate","srv_diff_host_rate",
        "dst_host_count","dst_host_srv_count","dst_host_same_srv_rate",
        "dst_host_diff_srv_rate","dst_host_same_src_port_rate",
        "dst_host_srv_diff_host_rate","dst_host_serror_rate",
        "dst_host_srv_serror_rate","dst_host_rerror_rate",
        "dst_host_srv_rerror_rate","label","difficulty"
    ]

    df = pd.read_csv(
        DATA_PATH,
        names=column_names
    )

    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)

    X = df[features]

    y = df["label"].apply(
        lambda x: 0 if x == "normal" else 1
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_test_scaled = scaler.transform(X_test)

    # RANDOM FOREST

    rf_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=25,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    rf_model.fit(
        X_train_scaled,
        y_train
    )

    rf_pred = rf_model.predict(
        X_test_scaled
    )

    rf_prob = rf_model.predict_proba(
        X_test_scaled
    )[:, 1]

    rf_accuracy = accuracy_score(
        y_test,
        rf_pred
    )

    rf_f1 = f1_score(
        y_test,
        rf_pred
    )

    rf_cm = confusion_matrix(
        y_test,
        rf_pred
    )

    rf_report = classification_report(
        y_test,
        rf_pred
    )

    rf_auc = roc_auc_score(
        y_test,
        rf_prob
    )

    rf_fpr, rf_tpr, _ = roc_curve(
        y_test,
        rf_prob
    )

    # LOGISTIC REGRESSION

    lr_model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    )

    lr_model.fit(
        X_train_scaled,
        y_train
    )

    lr_pred = lr_model.predict(
        X_test_scaled
    )

    lr_prob = lr_model.predict_proba(
        X_test_scaled
    )[:, 1]

    lr_accuracy = accuracy_score(
        y_test,
        lr_pred
    )

    lr_f1 = f1_score(
        y_test,
        lr_pred
    )

    lr_cm = confusion_matrix(
        y_test,
        lr_pred
    )

    lr_report = classification_report(
        y_test,
        lr_pred
    )

    lr_auc = roc_auc_score(
        y_test,
        lr_prob
    )

    lr_fpr, lr_tpr, _ = roc_curve(
        y_test,
        lr_prob
    )

    return (
        rf_model,
        lr_model,
        scaler,
        rf_accuracy,
        rf_f1,
        rf_cm,
        rf_report,
        rf_auc,
        rf_fpr,
        rf_tpr,
        lr_accuracy,
        lr_f1,
        lr_cm,
        lr_report,
        lr_auc,
        lr_fpr,
        lr_tpr
    )

(
    rf_model,
    lr_model,
    scaler,
    rf_accuracy,
    rf_f1,
    rf_cm,
    rf_report,
    rf_auc,
    rf_fpr,
    rf_tpr,
    lr_accuracy,
    lr_f1,
    lr_cm,
    lr_report,
    lr_auc,
    lr_fpr,
    lr_tpr
) = load_and_train()

st.title("DoS Attack Detection System")

st.subheader("Algorithm Comparison")

comparison_df = pd.DataFrame({
    "Algorithm": [
        "Random Forest",
        "Logistic Regression"
    ],
    "Accuracy": [
        round(rf_accuracy * 100, 2),
        round(lr_accuracy * 100, 2)
    ],
    "F1 Score": [
        round(rf_f1 * 100, 2),
        round(lr_f1 * 100, 2)
    ],
    "ROC AUC": [
        round(rf_auc * 100, 2),
        round(lr_auc * 100, 2)
    ]
})

st.dataframe(comparison_df)

st.subheader("Enter Network Traffic Details")

col1, col2 = st.columns(2)

with col1:

    duration = st.number_input("Duration", 0, 100000, 1)

    src_bytes = st.number_input("Source Bytes", 0, 1000000, 5000)

    dst_bytes = st.number_input("Destination Bytes", 0, 1000000, 0)

    count = st.number_input("Connection Count", 0, 500, 200)

    srv_count = st.number_input("Service Count", 0, 500, 190)

    same_srv_rate = st.slider("Same Service Rate", 0.0, 1.0, 0.98)

    serror_rate = st.slider("Serror Rate", 0.0, 1.0, 0.0)

with col2:

    srv_serror_rate = st.slider("Srv Serror Rate", 0.0, 1.0, 0.0)

    rerror_rate = st.slider("Rerror Rate", 0.0, 1.0, 0.0)

    srv_rerror_rate = st.slider("Srv Rerror Rate", 0.0, 1.0, 0.0)

    dst_host_count = st.number_input("Destination Host Count", 0, 500, 255)

    dst_host_srv_count = st.number_input("Destination Host Service Count", 0, 500, 255)

    dst_host_same_srv_rate = st.slider(
        "Destination Host Same Service Rate",
        0.0,
        1.0,
        0.01
    )

    dst_host_serror_rate = st.slider(
        "Destination Host Serror Rate",
        0.0,
        1.0,
        0.0
    )

if st.button("Detect Attack"):

    input_data = np.array([[
        duration,
        src_bytes,
        dst_bytes,
        count,
        srv_count,
        same_srv_rate,
        serror_rate,
        srv_serror_rate,
        rerror_rate,
        srv_rerror_rate,
        dst_host_count,
        dst_host_srv_count,
        dst_host_same_srv_rate,
        dst_host_serror_rate
    ]])

    input_scaled = scaler.transform(input_data)

    # RANDOM FOREST PREDICTION

    rf_prediction = rf_model.predict(input_scaled)

    rf_probability = rf_model.predict_proba(input_scaled)

    rf_attack_prob = rf_probability[0][1] * 100

    # LOGISTIC REGRESSION PREDICTION

    lr_prediction = lr_model.predict(input_scaled)

    lr_probability = lr_model.predict_proba(input_scaled)

    lr_attack_prob = lr_probability[0][1] * 100

    st.subheader("Prediction Comparison")

    result_df = pd.DataFrame({
        "Algorithm": [
            "Random Forest",
            "Logistic Regression"
        ],
        "Attack Probability": [
            round(rf_attack_prob, 2),
            round(lr_attack_prob, 2)
        ]
    })

    st.dataframe(result_df)

    if rf_attack_prob > 80:
        st.error("Random Forest : HIGH DoS Attack")

    elif rf_attack_prob > 50:
        st.warning("Random Forest : MEDIUM Suspicious Traffic")

    else:
        st.success("Random Forest : LOW Normal Traffic")

    if lr_attack_prob > 80:
        st.error("Logistic Regression : HIGH DoS Attack")

    elif lr_attack_prob > 50:
        st.warning("Logistic Regression : MEDIUM Suspicious Traffic")

    else:
        st.success("Logistic Regression : LOW Normal Traffic")

    st.subheader("Confusion Matrix Comparison")

    col3, col4 = st.columns(2)

    with col3:

        st.write("Random Forest")

        fig1, ax1 = plt.subplots()

        ax1.imshow(rf_cm)

        for i in range(len(rf_cm)):
            for j in range(len(rf_cm[0])):
                ax1.text(j, i, rf_cm[i, j], ha="center", va="center")

        ax1.set_xlabel("Predicted")

        ax1.set_ylabel("Actual")

        st.pyplot(fig1)

    with col4:

        st.write("Logistic Regression")

        fig2, ax2 = plt.subplots()

        ax2.imshow(lr_cm)

        for i in range(len(lr_cm)):
            for j in range(len(lr_cm[0])):
                ax2.text(j, i, lr_cm[i, j], ha="center", va="center")

        ax2.set_xlabel("Predicted")

        ax2.set_ylabel("Actual")

        st.pyplot(fig2)

    st.subheader("ROC Curve Comparison")

    fig3, ax3 = plt.subplots()

    ax3.plot(
        rf_fpr,
        rf_tpr,
        label=f"Random Forest AUC = {round(rf_auc, 2)}"
    )

    ax3.plot(
        lr_fpr,
        lr_tpr,
        label=f"Logistic Regression AUC = {round(lr_auc, 2)}"
    )

    ax3.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    ax3.set_xlabel("False Positive Rate")

    ax3.set_ylabel("True Positive Rate")

    ax3.legend()

    st.pyplot(fig3)

    st.subheader("Feature Importance")

    importance = rf_model.feature_importances_

    fig4, ax4 = plt.subplots(figsize=(12, 5))

    ax4.bar(features, importance)

    plt.xticks(rotation=90)

    st.pyplot(fig4)

    st.subheader("Classification Reports")

    col5, col6 = st.columns(2)

    with col5:

        st.write("Random Forest Report")

        st.text(rf_report)

    with col6:

        st.write("Logistic Regression Report")

        st.text(lr_report)

st.write("--------------------------------------")

st.caption("DoS Detection System using Machine Learning")