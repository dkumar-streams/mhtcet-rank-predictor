import streamlit as st
import pandas as pd
import numpy as np
import pickle

model=pickle.load(open("model.pkl","rb"))
ct=pickle.load(open("transformer.pkl","rb"))


st.title("MHT-CET Rank  Predictor")

category = st.selectbox("Select Category", ["Open", "OBC", "SC", "ST", "EWS","TFWS"])
percentile = st.number_input("Enter Percentile", min_value=0.0, max_value=100.0, step=0.1)

if st.button("Predict Rank"):
    input_df = pd.DataFrame([[category, percentile]], columns=["Category", "Percentile"])
    input_transformed = ct.transform(input_df)
    prediction = model.predict(input_transformed)
    st.success(f"Predicted Rank: {int(prediction[0])}")