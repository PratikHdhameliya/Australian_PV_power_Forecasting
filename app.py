import streamlit as st
from inference import run_inference
from functions import show_results

st.title("Day-ahead PV Forecast")

@st.cache_data  # runs inference once, then reuses the result
def get_results():
    return run_inference()

show_results(get_results())