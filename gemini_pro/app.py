from dotenv import load_dotenv
load_dotenv()

import streamlit as st
import os
import google.generativeai as genai
import time

genai.configure(api_key = os.getenv("GEMINI_API_KEY"))


model = genai.GenerativeModel("gemini-3.8-flash")


def get_gemini_response(query):
    response = model.generate_content(query)
    return response.text



st.set_page_config(page_title="Q&A Demo")

st.header("Gemini LLM Application")

input = st.text_input("Input: ", key="input")
submit = st.button("Ask the question")

## When submit is clicked
if submit:
    start = time.perf_counter()
    response = get_gemini_response(input)
    end = time.perf_counter()
    st.subheader("The Response is")
    st.write(response)
    st.write(f"Response time: {end - start:.4f} seconds")