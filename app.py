import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, accuracy_score

st.title("AI-ML: Regression or Classification Models App")
st.write("Upload a dataset and choose a target column")

uploaded_file = st.file_uploader("Upload dataset", type=["csv", "xlsx"])
@st.cache_resource
def train_models(X_train, X_test, y_train, y_test, problem_type):
    if problem_type == "Regression":
        lin_reg = LinearRegression().fit(X_train, y_train)
        rf_reg = RandomForestRegressor().fit(X_train, y_train)

        return {
            "lin_reg": lin_reg,
            "rf_reg": rf_reg,
            "r2_lr": r2_score(y_test, lin_reg.predict(X_test)),
            "r2_rf": r2_score(y_test, rf_reg.predict(X_test)),
        }
    else:
        log_reg = LogisticRegression(max_iter=1000).fit(X_train, y_train)
        rf_clf = RandomForestClassifier().fit(X_train, y_train)

        return {
            "log_reg": log_reg,
            "rf_clf": rf_clf,
            "acc_lr": accuracy_score(y_test, log_reg.predict(X_test)),
            "acc_rf": accuracy_score(y_test, rf_clf.predict(X_test)),
        }

if uploaded_file:

    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    
    if df.shape[0] > 100000:
        st.error("Dataset too large (>100k rows). Use a smaller dataset.")
        st.stop()

    st.write("### Preview of Dataset")
    st.dataframe(df.head())
    
    st.write("### Correlation Heatmap")
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] > 1:
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
        st.pyplot(fig)
    else:
        st.write("Not enough numeric columns.")

    target_column = st.selectbox("Select Target Column", df.columns)

    if target_column:

        problem_type = "Classification" if df[target_column].nunique() <= 10 else "Regression"
        st.write(f"Problem Type: **{problem_type}**")

       
        features = st.multiselect(
            "Select Features",
            [col for col in df.columns if col != target_column],
            default=[col for col in df.columns if col != target_column]
        )

        if not features:
            st.error("Select at least one feature.")
            st.stop()

        X = df[features].copy()
        y = df[target_column]
        
        if X.isnull().any().any():
            num_cols = X.select_dtypes(include=[np.number]).columns
            cat_cols = X.select_dtypes(exclude=[np.number]).columns

            if len(num_cols) > 0:
                X[num_cols] = SimpleImputer(strategy="mean").fit_transform(X[num_cols])

            if len(cat_cols) > 0:
                X[cat_cols] = SimpleImputer(strategy="most_frequent").fit_transform(X[cat_cols])

        scaler = StandardScaler()
        encoder = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')

        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=['object', 'string', 'category']).columns

        X_num = pd.DataFrame()
        X_cat = pd.DataFrame()

        if len(numeric_cols) > 0:
            X_num = pd.DataFrame(
                scaler.fit_transform(X[numeric_cols]),
                columns=numeric_cols,
                index=X.index
            )

        if len(categorical_cols) > 0:
            encoded = encoder.fit_transform(X[categorical_cols])
            cols = encoder.get_feature_names_out(categorical_cols)
            X_cat = pd.DataFrame(encoded, columns=cols, index=X.index)

        X = pd.concat([X_num, X_cat], axis=1)

        
        if problem_type == "Classification" and y.dtype == "object":
            y = LabelEncoder().fit_transform(y)

        if X.empty:
            st.error("No valid features.")
            st.stop()

        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        results = train_models(X_train, X_test, y_train, y_test, problem_type)

        st.write("### Model Performance")
        if problem_type == "Regression":
            st.write(f"Linear Regression R²: {results['r2_lr']:.2f}")
            st.write(f"Random Forest R²: {results['r2_rf']:.2f}")
        else:
            st.write(f"Logistic Regression Accuracy: {results['acc_lr']:.2f}")
            st.write(f"Random Forest Accuracy: {results['acc_rf']:.2f}")

        fig, ax = plt.subplots()
        ax.plot(y_test.values, label="Actual")
        ax.plot(results["rf_reg"].predict(X_test), label="RF")
        ax.legend()
        st.pyplot(fig)

        st.write("## Predict New Data")

        user_input = {}

        for col in features:
            if pd.api.types.is_numeric_dtype(df[col]):
                user_input[col] = st.number_input(
                    f"{col}",
                    value=float(df[col].mean())
                )
            else:
                user_input[col] = st.selectbox(
                    f"{col}",
                    df[col].dropna().unique()
                )

        input_df = pd.DataFrame([user_input])

        input_num = input_df.select_dtypes(include=[np.number])
        input_cat = input_df.select_dtypes(exclude=[np.number])

        if len(input_num) > 0:
            input_num = scaler.transform(input_num)

        if len(input_cat) > 0:
            input_cat = encoder.transform(input_cat)

        input_final = np.hstack(
            [arr for arr in [input_num, input_cat] if len(arr) > 0]
        )

        input_final = pd.DataFrame(input_final, columns=X.columns)

        if problem_type == "Regression":
            st.write("### Predictions")
            st.write("Linear Regression:", results["lin_reg"].predict(input_final)[0])
            st.write("Random Forest:", results["rf_reg"].predict(input_final)[0])

        else:
            st.write("### Predictions")
            st.write("Logistic Regression:", results["log_reg"].predict(input_final)[0])
            st.write("Random Forest:", results["rf_clf"].predict(input_final)[0])

else:
    st.info("Upload a dataset to begin.")