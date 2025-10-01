import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

# Page Config
st.set_page_config(page_title="Breast Cancer Detection", layout="wide")
st.title("Breast Cancer Detection App")

# Load Dataset from sklearn
@st.cache_data
def load_data():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["diagnosis"] = ["M" if x == 0 else "B" for x in data.target]  # 0=malignant,1=benign
    return df

df = load_data()
st.write("### Dataset Sample")
st.dataframe(df.head())

# Split Data
# -----------------------------
X = df.drop(columns=["diagnosis"]) 
y = df["diagnosis"]                
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train Model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
st.write(f"✅ Model Accuracy: *{accuracy:.2f}*")

# Sidebar: User Input for Prediction
st.sidebar.header("🔍 Enter Patient Data")

def user_input_features():
    inputs = {}
        for col in X.columns[:10]:
        inputs[col] = st.sidebar.slider(
            col, float(X[col].min()), float(X[col].max()), float(X[col].mean()))
    return pd.DataFrame([inputs])
input_df = user_input_features()
st.write("### 🔎 Patient Data Entered")
st.dataframe(input_df)

# Predict on User Input
prediction = model.predict(input_df)[0]
prediction_proba = model.predict_proba(input_df)[0]

st.subheader("🎯 Prediction Result")
if prediction == "M":
    st.error("⚠️ The model predicts: *Malignant Tumor*")
else:
    st.success("✅ The model predicts: *Benign Tumor*")

st.write("Prediction Probabilities:", 
         {"Benign": f"{prediction_proba[0]*100:.2f}%", 
          "Malignant": f"{prediction_proba[1]*100:.2f}%"})

# Graph 1: Correlation Heatmap
st.subheader("📊 Correlation Heatmap")
fig, ax = plt.subplots(figsize=(12, 6))
sns.heatmap(df.corr(), annot=False, cmap="coolwarm", ax=ax)
st.pyplot(fig)

# Graph 2: Confusion Matrix
st.subheader("✅ Confusion Matrix")
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
            xticklabels=["Benign","Malignant"], 
            yticklabels=["Benign","Malignant"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
st.pyplot(fig)

# Graph 3: Feature Importance
st.subheader("🌟 Feature Importance")
importances = model.feature_importances_
feature_names = X.columns
feat_importance = pd.Series(importances, index=feature_names).sort_values(ascending=False)[:15]  
st.bar_chart(feat_importance)

# Graph 4: Scatter Plot
st.subheader("🔍 Scatter Plot of Two Features")
if "mean radius" in df.columns and "mean texture" in df.columns:
    fig = px.scatter(df, x="mean radius", y="mean texture", color="diagnosis", title="Scatter Plot")
    st.plotly_chart(fig)
else:
    st.warning("Columns 'mean radius' and 'mean texture' not found in dataset.")