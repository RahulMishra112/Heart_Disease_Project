
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report
)

from sklearn.inspection import permutation_importance

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Heart Disease Risk Prediction",
    page_icon="❤️",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
h1 {
    color: #17365D;
}
h2, h3 {
    color: #24476B;
}
.metric-card {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    box-shadow: 0px 2px 8px rgba(0,0,0,0.08);
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# DATASET
# --------------------------------------------------

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

@st.cache_data
def load_dataset():
    df = pd.read_csv(
        URL,
        header=None,
        names=COLUMNS,
        na_values="?"
    )

    for col in COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

st.sidebar.title("❤️ Heart Disease AI")
st.sidebar.markdown("---")

try:
    df = load_dataset()
    st.sidebar.success("UCI Dataset Loaded")
except Exception:
    st.sidebar.warning("Automatic download failed.")
    uploaded_file = st.sidebar.file_uploader(
        "Upload processed.cleveland.data",
        type=["data", "csv"]
    )

    if uploaded_file is None:
        st.error("Please upload the Cleveland Heart Disease dataset.")
        st.stop()

    df = pd.read_csv(
        uploaded_file,
        header=None,
        names=COLUMNS,
        na_values="?"
    )

    for col in COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# --------------------------------------------------
# DATA PREPROCESSING
# --------------------------------------------------

# Original target:
# 0 = No heart disease
# 1,2,3,4 = Heart disease

df["target"] = (df["target"] > 0).astype(int)

X = df.drop("target", axis=1)
y = df["target"]

# --------------------------------------------------
# MODEL TRAINING
# --------------------------------------------------

@st.cache_resource
def train_models(data, target):

    X_train, X_test, y_train, y_test = train_test_split(
        data,
        target,
        test_size=0.20,
        random_state=42,
        stratify=target
    )

    model_definitions = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            max_depth=8
        ),
        "SVM": SVC(
            probability=True,
            kernel="rbf",
            random_state=42
        )
    }

    trained_models = {}
    results = []

    for name, classifier in model_definitions.items():

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", classifier)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        cv_scores = cross_val_score(
            pipeline,
            data,
            target,
            cv=5,
            scoring="accuracy"
        )

        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "ROC-AUC": roc_auc_score(y_test, probabilities),
            "CV Accuracy": cv_scores.mean()
        }

        results.append(metrics)

        trained_models[name] = pipeline

    return (
        trained_models,
        pd.DataFrame(results),
        X_train,
        X_test,
        y_train,
        y_test
    )


models, results, X_train, X_test, y_train, y_test = train_models(X, y)

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Heart Disease Prediction",
        "Model Comparison",
        "Feature Importance",
        "Dataset Analysis",
        "About Project"
    ]
)

# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.title("❤️ Heart Disease Risk Prediction")
    st.subheader("Explainable Heart Disease Prediction Using Classical ML")

    st.write(
        "An intelligent machine learning application "
        "to predict the presence or absence of heart disease "
        "using clinical attributes."
    )

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Patients", len(df))
    col2.metric("Clinical Features", X.shape[1])
    col3.metric("ML Models", len(models))
    col4.metric("Missing Values", int(df.isnull().sum().sum()))

    st.markdown("### Dataset Overview")

    c1, c2 = st.columns(2)

    with c1:
        st.write("**Dataset Preview**")
        st.dataframe(df.head(10), use_container_width=True)

    with c2:
        st.write("**Target Distribution**")
        fig, ax = plt.subplots()
        df["target"].value_counts().sort_index().plot(
            kind="bar",
            ax=ax
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["No Disease", "Disease"], rotation=0)
        ax.set_ylabel("Number of Patients")
        st.pyplot(fig)

    st.markdown("### Model Performance")
    st.dataframe(
        results.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}",
            "ROC-AUC": "{:.2%}",
            "CV Accuracy": "{:.2%}"
        }),
        use_container_width=True
    )

# --------------------------------------------------
# HEART DISEASE PREDICTION
# --------------------------------------------------

elif page == "Heart Disease Prediction":

    st.title("🩺 Patient Heart Disease Prediction")

    st.write("Enter the patient's clinical information below.")

    with st.form("prediction_form"):

        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=45
            )

            sex = st.selectbox(
                "Sex",
                [0, 1],
                format_func=lambda x: "Female" if x == 0 else "Male"
            )

            cp = st.selectbox(
                "Chest Pain Type (cp)",
                [1, 2, 3, 4]
            )

            trestbps = st.number_input(
                "Resting Blood Pressure",
                50, 250, 120
            )

            chol = st.number_input(
                "Serum Cholesterol",
                50, 700, 200
            )

        with col2:
            fbs = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dl",
                [0, 1]
            )

            restecg = st.selectbox(
                "Resting ECG",
                [0, 1, 2]
            )

            thalach = st.number_input(
                "Maximum Heart Rate",
                50, 250, 150
            )

            exang = st.selectbox(
                "Exercise Induced Angina",
                [0, 1]
            )

            oldpeak = st.number_input(
                "ST Depression (oldpeak)",
                0.0, 10.0, 1.0, step=0.1
            )

        with col3:
            slope = st.selectbox(
                "Slope of ST Segment",
                [1, 2, 3]
            )

            ca = st.selectbox(
                "Number of Major Vessels (ca)",
                [0, 1, 2, 3, 4]
            )

            thal = st.selectbox(
                "Thal",
                [3, 6, 7]
            )

            selected_model = st.selectbox(
                "Select ML Model",
                list(models.keys())
            )

            threshold = st.slider(
                "Classification Threshold",
                0.10, 0.90, 0.50, 0.05
            )

        submit = st.form_submit_button(
            "Predict Heart Disease Risk",
            use_container_width=True
        )

    if submit:

        patient = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }])

        model = models[selected_model]

        probability = model.predict_proba(patient)[0][1]

        prediction = int(probability >= threshold)

        st.markdown("---")
        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Heart Disease Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:
            if prediction == 1:
                st.error("Heart Disease: Positive Prediction")
            else:
                st.success("Heart Disease: Negative Prediction")

        st.progress(float(probability))

        st.info(
            f"Model: {selected_model} | "
            f"Threshold: {threshold:.2f}"
        )

        st.warning(
            "This is an educational ML prediction, not a medical "
            "diagnosis. Consult a qualified healthcare professional."
        )

# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

elif page == "Model Comparison":

    st.title("📊 Machine Learning Model Comparison")

    st.write("Performance comparison of five classical ML algorithms.")

    st.dataframe(
        results.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}",
            "ROC-AUC": "{:.2%}",
            "CV Accuracy": "{:.2%}"
        }),
        use_container_width=True
    )

    st.subheader("Accuracy Comparison")

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=results,
        x="Model",
        y="Accuracy",
        ax=ax
    )

    ax.set_ylim(0, 1)
    plt.xticks(rotation=25)
    st.pyplot(fig)

    st.subheader("ROC Curve Comparison")

    fig, ax = plt.subplots(figsize=(8, 6))

    for name, model in models.items():

        probabilities = model.predict_proba(X_test)[:, 1]

        fpr, tpr, _ = roc_curve(y_test, probabilities)

        auc = roc_auc_score(y_test, probabilities)

        ax.plot(
            fpr,
            tpr,
            label=f"{name} (AUC={auc:.3f})"
        )

    ax.plot([0, 1], [0, 1], linestyle="--")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()

    st.pyplot(fig)

    # Confusion matrix
    selected = st.selectbox(
        "Select model for Confusion Matrix",
        list(models.keys()),
        key="confusion_model"
    )

    predictions = models[selected].predict(X_test)

    cm = confusion_matrix(y_test, predictions)

    fig, ax = plt.subplots()

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Disease", "Disease"],
        yticklabels=["No Disease", "Disease"],
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig)

# --------------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------------

elif page == "Feature Importance":

    st.title("🔍 Explainable AI - Feature Importance")

    selected = st.selectbox(
        "Select Model",
        list(models.keys())
    )

    model = models[selected]

    classifier = model.named_steps["model"]

    if hasattr(classifier, "feature_importances_"):

        importance = classifier.feature_importances_

    elif hasattr(classifier, "coef_"):

        importance = np.abs(classifier.coef_[0])

    else:

        with st.spinner("Calculating permutation importance..."):

            perm = permutation_importance(
                model,
                X_test,
                y_test,
                n_repeats=10,
                random_state=42,
                scoring="accuracy"
            )

            importance = perm.importances_mean

    importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": importance
    }).sort_values(
        by="Importance",
        ascending=False
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Feature",
        ax=ax
    )

    ax.set_title(f"Feature Importance - {selected}")

    st.pyplot(fig)

    st.subheader("Feature Importance Table")
    st.dataframe(importance_df, use_container_width=True)

    st.info(
        "Feature importance indicates how much a feature contributes "
        "to a model's predictions. It does not establish causation."
    )

# --------------------------------------------------
# DATASET ANALYSIS
# --------------------------------------------------

elif page == "Dataset Analysis":

    st.title("📈 Exploratory Data Analysis")

    st.subheader("Statistical Summary")
    st.dataframe(df.describe(), use_container_width=True)

    st.subheader("Missing Values")

    missing = df.isnull().sum()

    st.bar_chart(missing)

    st.subheader("Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )

    st.pyplot(fig)

    st.subheader("Age Distribution")

    fig, ax = plt.subplots()

    sns.histplot(
        df,
        x="age",
        hue="target",
        kde=True,
        ax=ax
    )

    st.pyplot(fig)

    st.subheader("Cholesterol Distribution")

    fig, ax = plt.subplots()

    sns.boxplot(
        data=df,
        x="target",
        y="chol",
        ax=ax
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No Disease", "Disease"])

    st.pyplot(fig)

    st.subheader("Download Dataset")

    st.download_button(
        "Download Processed Dataset",
        data=df.to_csv(index=False),
        file_name="heart_disease_processed.csv",
        mime="text/csv"
    )

# --------------------------------------------------
# ABOUT PROJECT
# --------------------------------------------------

elif page == "About Project":

    st.title("About This Project")

    st.markdown("""
    ### Explainable Heart Disease Risk Prediction Using Classical ML

    **Objective:**

    Predict the presence or absence of heart disease using
    clinical attributes and identify important risk factors.

    ### Dataset
    - Name: UCI Heart Disease Dataset
    - Source: Cleveland Heart Disease
    - Classification: Binary Classification

    ### Machine Learning Algorithms

    1. Logistic Regression
    2. K-Nearest Neighbors
    3. Decision Tree
    4. Random Forest
    5. Support Vector Machine

    ### Evaluation Metrics

    - Accuracy
    - Precision
    - Recall
    - F1 Score
    - ROC-AUC
    - 5-Fold Cross Validation

    ### Technologies

    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Matplotlib
    - Seaborn
    - Streamlit

    ### Dataset Source

    https://archive.ics.uci.edu/dataset/45/heart+disease
    """)

    st.success("Heart Disease ML Project")
