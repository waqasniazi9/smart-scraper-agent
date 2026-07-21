import os
import re
import io
import asyncio
import requests
from bs4 import BeautifulSoup
import streamlit as st
import pandas as pd
from openai import OpenAI
from pydantic import BaseModel

# Set up page configurations
st.set_page_config(page_title="AI Smart Scraper", page_icon="🤖")
st.title("🤖 Smart Scraper & Summarizer")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
if not OPENAI_API_KEY:
    st.error(
        "Please set the OPENAI_API_KEY environment variable before running this app.")
    st.stop()

client = OpenAI(api_key=OPENAI_API_KEY)


class ExtractedAnswer(BaseModel):
    answer: str
    source_sentence: str


def clean_html(url: str) -> str:
    """Scrapes a URL and returns clean text."""
    try:
        res = requests.get(
            url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        soup = BeautifulSoup(res.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.extract()
        return re.sub(r"\s+", " ", soup.get_text()).strip()
    except Exception as e:
        return ""


# UI Input Layout
url_input = st.text_input("Enter Webpage URL:", value="https://wikipedia.org")
user_question = st.text_input("What do you want to extract?",
                              value="Who created Python and when was it first released?")
run_button = st.button("🚀 Run Extraction")

if run_button:
    if not url_input.strip() or not user_question.strip():
        st.error("Please fill out both fields!")
    else:
        st.info("Scraping webpage text content context...")
        text_payload = clean_html(url_input.strip())

        if not text_payload:
            st.error("Could not fetch text from that URL.")
        else:
            st.info("Asking AI Agent to extract factual data...")
            # Enforce zero-hallucination structured parsing rules
            response = client.beta.chat.completions.parse(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "Answer the question using ONLY the provided text. Extract the exact literal source_sentence. If not found, reply 'Not found'."},
                    {"role": "user",
                        "content": f"Text:\n{text_payload[:150000]}\n\nQuestion: {user_question}"}
                ],
                response_format=ExtractedAnswer,
                temperature=0.0
            )

            result = response.choices[0].message.parsed

            st.success("Extraction Completed!")
            st.write(f"**Answer:** {result.answer}")
            st.write(f"**Source Proof:** *\"{result.source_sentence}\"*")

            # Create a simple Excel document summary report instantly
            df = pd.DataFrame([{
                "URL": url_input,
                "Question": user_question,
                "Answer": result.answer,
                "Proof": result.source_sentence
            }])
            buffer = io.BytesIO()
            with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
                df.to_excel(writer, index=False)

            st.download_button(
                label="📊 Download Excel Report",
                data=buffer.getvalue(),
                file_name="scraper_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
