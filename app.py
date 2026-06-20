import streamlit as st
import pandas as pd
import numpy as np
import joblib


similarity_df = pd.read_csv("product_similarity_matrix.csv", index_col=0)
kmeans = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")

def predict_segment(recency, frequency, monetary):
    customer_data = pd.DataFrame([[recency, frequency, monetary]], columns=["Recency", "Frequency", "Monetary"])
    customer_data_scaled = scaler.transform(customer_data)
    cluster_label = kmeans.predict(customer_data_scaled)[0]
    segment_map = {
    2: "High-Value",
    3: "High-Value",
    0: "Regular",
    1: "At-Risk"
}

    segment_name = segment_map.get(cluster_label, f"Cluster {cluster_label}")
    return cluster_label, segment_name

def recommend_items(input_item, similarity_df, top_n=5):
    input_item = input_item.strip().upper()
    if input_item not in similarity_df.columns:
        return f"⚠️ Product '{input_item}' not found. Please check the spelling or try another item."
    similar_items = similarity_df[input_item].drop(input_item)
    recommended = similar_items.sort_values(ascending=False).head(top_n)
    return recommended.index.tolist()

st.set_page_config(page_title="Customer & Product Insights", layout="centered")
st.title(" Customer Segmentation | Product Recommendation")

tab1, tab2, tab3 = st.tabs(["🏠 Home", "📊 Segmentation", "🔎 Recommendation"])

with tab1:
    st.header("Welcome")
    st.markdown("Use the tabs above to explore customer segmentation and product recommendations.")

with tab2:
    st.header("Customer Segmentation")
    recency = st.number_input("Recency (days since last purchase)", min_value=0)
    frequency = st.number_input("Frequency (number of purchases)", min_value=0)
    monetary = st.number_input("Monetary (total spend)", min_value=0.0)

    if st.button("Predict Segment"):
        label, name = predict_segment(recency, frequency, monetary)
        st.subheader("🧬 Prediction Result")
        st.success(f"This customer belongs to: **{name}** (Cluster {label})")

with tab3:
    st.header("Product Recommendation")
    input_item = st.text_input("Enter Product Name")
    if st.button("Recommend"):
        output = recommend_items(input_item, similarity_df)
        if isinstance(output, str):
            st.warning(output)
        else:
            st.subheader("💡 Recommended Products:")
            for item in output:
                st.write(f"- {item}")
