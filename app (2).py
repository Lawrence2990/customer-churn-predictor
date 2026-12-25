import joblib, shap, streamlit as st, matplotlib.pyplot as plt

model, X, t = joblib.load("churn.joblib")
i = st.number_input("Customer row", 0, len(X) - 1, 0)
row = X.iloc[[i]]
prob = model.predict_proba(row)[0, 1]
st.metric("Churn probability", f"{prob:.0%}")
st.write("Contact this customer" if prob >= t else "No action needed")
shap.plots.waterfall(shap.TreeExplainer(model)(row)[0], show=False)
st.pyplot(plt.gcf())
