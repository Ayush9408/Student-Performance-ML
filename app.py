import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="Student Performance Predictor", page_icon="📚", layout="wide")
st.title("📚 Student Performance Analysis & Prediction")
st.caption("A demonstration machine-learning project using a synthetic practice dataset.")

@st.cache_data
def load_data():
    return pd.read_csv("student_performance.csv")

df = load_data()
features = ["study_hours", "attendance", "previous_score", "assignments_completed"]
target = "final_score"
X, y = df[features], df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=150, random_state=42)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

c1, c2, c3 = st.columns(3)
c1.metric("Students in dataset", len(df))
c2.metric("Average final score", f"{df.final_score.mean():.1f}/100")
c3.metric("Model R² (test set)", f"{r2_score(y_test, predictions):.2f}")

st.subheader("Explore the dataset")
st.dataframe(df, use_container_width=True)
left, right = st.columns(2)
with left:
    st.subheader("Study hours vs final score")
    fig, ax = plt.subplots()
    ax.scatter(df.study_hours, df.final_score)
    ax.set_xlabel("Study hours per day")
    ax.set_ylabel("Final score")
    st.pyplot(fig)
with right:
    st.subheader("Attendance vs final score")
    fig, ax = plt.subplots()
    ax.scatter(df.attendance, df.final_score)
    ax.set_xlabel("Attendance (%)")
    ax.set_ylabel("Final score")
    st.pyplot(fig)

st.subheader("Predict a student's final score")
a, b = st.columns(2)
with a:
    hours = st.slider("Study hours per day", 0.0, 12.0, 4.0, 0.5)
    attendance = st.slider("Attendance (%)", 0, 100, 80)
with b:
    previous = st.slider("Previous exam score", 0, 100, 65)
    assignments = st.slider("Assignments completed (out of 10)", 0, 10, 7)
if st.button("Predict score", type="primary"):
    score = model.predict(pd.DataFrame([[hours, attendance, previous, assignments]], columns=features))[0]
    st.success(f"Estimated final score: {score:.1f}/100")

st.info("Educational demo only. The included data is synthetic and is not real student or company data.")
with st.expander("Model evaluation"):
    st.write(f"Mean Absolute Error: {mean_absolute_error(y_test, predictions):.2f}")
    st.write(f"R² score: {r2_score(y_test, predictions):.3f}")
