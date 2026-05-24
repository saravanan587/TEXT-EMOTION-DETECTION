import streamlit as st
from transformers import pipeline
import pandas as pd
import altair as alt

# Page Config matching his Case Study Report
st.set_page_config(page_title="Emotion Detection System", layout="centered")
st.title("Text Emotion Detection System")
st.subheader("Student: SARAVANAN G | Reg No: 2117250020385")

# 1. Load the Emotion Classifier (Transformer Model)
@st.cache_resource
def load_model():
    # This model detects: joy, sadness, anger, fear, surprise, love
    return pipeline("text-classification", model="bhadresh-savani/distilbert-base-uncased-emotion", top_k=None)

classifier = load_model()

# 2. Input Module
with st.form(key='emotion_form'):
    raw_text = st.text_area("Enter text to analyze emotions:")
    submit_text = st.form_submit_button(label='Analyze')

if submit_text and raw_text:
    # 3. Processing & Classification Module
    results = classifier(raw_text)[0]
    
    # Format results for visualization
    df = pd.DataFrame(results)
    df.columns = ['Emotion', 'Confidence Score']
    
    # 4. Output Visualization Module
    # Highlight the top emotion
    top_emotion = df.iloc[0]['Emotion'].upper()
    st.success(f"Detected Emotion: **{top_emotion}**")
    
    # Graphical Insight: Bar Chart of all detected emotions[cite: 2]
    chart = alt.Chart(df).mark_bar().encode(
        x='Confidence Score',
        y=alt.Y('Emotion', sort='-x'),
        color='Emotion'
    ).properties(width=600, height=300)
    
    st.altair_chart(chart)
    
    # 5. Explainable AI Feature (Recommended in Report)[cite: 2]
    with st.expander("See Detailed Confidence Scores"):
        st.table(df)
