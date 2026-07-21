import os
import json
import re
import asyncio
import sqlite3
import hashlib
from typing import List, Dict, Any
import requests
from bs4 import BeautifulSoup
import aiohttp

# FastAPI and OpenAI SDK components
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl
from openai import OpenAI
from pydantic import BaseModel as PydanticSchema

# 1. Initialize FastAPI Application
app = FastAPI(
    title="Smart Scraper Platform Backend",
    description="Asynchronous scraper backend with SQLite optimization caching.",
    version="3.0.0"
)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
if not OPENAI_API_KEY:
    raise RuntimeError(
        "Please set the OPENAI_API_KEY environment variable before starting the app.")

client = OpenAI(api_key=OPENAI_API_KEY)

# 2. Database Initialization (Persistent Storage Cache)
DB_FILE = "scraper_cache.db"


def init_db():
    """Creates a local SQLite cache table if it doesn't already exist."""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS extraction_cache (
            cache_key TEXT PRIMARY KEY,
            url TEXT,
            question TEXT,
            answer TEXT,
            source_sentence TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


init_db()


def generate_cache_key(url: str, question: str) -> str:
    """Generates a unique SHA-256 fingerprint hash for a given URL and question pair."""
    combined_string = f"{url.strip().lower()}|||{question.strip().lower()}"
    return hashlib.sha256(combined_string.encode('utf-8')).hexdigest()


def get_cached_result(url: str, question: str) -> Dict[str, Any] or None:
    """Checks the database for an identical query run history."""
    key = generate_cache_key(url, question)
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT answer, source_sentence FROM extraction_cache WHERE cache_key = ?", (key,))
    row = cursor.fetchone()
    conn.close()
    if row:
        return {"answer": row[0], "source_sentence": row[1], "cached": True}
    return None


def save_to_cache(url: str, question: str, answer: str, source_sentence: str):
    """Saves a newly extracted answer structure to save future computational credits."""
    key = generate_cache_key(url, question)
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO extraction_cache (cache_key, url, question, answer, source_sentence) VALUES (?, ?, ?, ?, ?)",
            (key, url, question, answer, source_sentence)
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"⚠️ Cache write error: {e}")

# 3. Model Output Schemas


class ExtractedAnswer(PydanticSchema):
    answer: str
    source_sentence: str


class BatchQueryRequest(BaseModel):
    urls: List[HttpUrl]
    question: str


SYSTEM_PROMPT = """
You are a factual, zero-hallucination data extraction agent. 
Your sole task is to answer the user's question using ONLY the provided Source Text.

CRITICAL RULES:
1. Extract the answer strictly from the provided text. 
2. Do not use any outside knowledge, assumptions, or extrapolations.
3. You must extract the exact, literal 'source_sentence' from the text that proves your answer.
4. If the text does not contain the answer, set 'answer' to "I cannot find the answer in the provided text." and 'source_sentence' to "".
"""

# 4. Web Scraping & Cleaning Layer (Jina AI & BeautifulSoup Fallback)


def clean_html_content(raw_html: str) -> str:
    soup = BeautifulSoup(raw_html, "html.parser")
    for element in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        element.extract()
    text = soup.get_text(separator=" ")
    return re.sub(r'\s+', ' ', text).strip()


async def async_fetch_and_clean(session: aiohttp.ClientSession, url: str) -> str:
    jina_url = f"https://jina.ai{url}"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "X-Return-Format": "markdown"
    }
    try:
        async with session.get(jina_url, headers=headers, timeout=15) as response:
            if response.status == 200:
                text_content = await response.text()
                return re.sub(r'\s+', ' ', text_content).strip()
    except Exception:
        pass

    try:
        async with session.get(url, headers={"User-Agent": headers["User-Agent"]}, timeout=10) as response:
            if response.status == 200:
                html_raw = await response.text()
                return clean_html_content(html_raw)
    except Exception:
        return ""
    return ""

# 5. Long Text Chunking and Summarization Handling


def chunk_text(text: str, chunk_size_chars: int = 150000) -> List[str]:
    words = text.split(" ")
    chunks = []
    current_chunk = []
    current_length = 0
    for word in words:
        if current_length + len(word) + 1 > chunk_size_chars:
            chunks.append(" ".join(current_chunk))
            current_chunk = [word]
            current_length = len(word)
        else:
            current_chunk.append(word)
            current_length += len(word) + 1
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks


def map_reduce_summarize(chunks: List[str], question: str) -> str:
    reduced_summaries = []
    map_prompt = (
        f"Analyze the following text segment and extract any facts, sentences, or information "
        f"that helps answer this question: '{question}'. "
        f"Ignore irrelevant text. If nothing is relevant, reply 'Nothing found'.\n\nSegment:\n"
    )
    for chunk in chunks:
        response = client.chat.completions.create(
            model='gpt-4o-mini',
            messages=[{"role": "user", "content": map_prompt + chunk}],
            temperature=0.0
        )
        content = response.choices.message.content
        if content and "Nothing found" not in content:
            reduced_summaries.append(content)
    return "\n\n".join(reduced_summaries)

# 6. Extraction Pipeline Engine


def process_single_source(cleaned_text: str, question: str, url: str) -> Dict[str, Any]:
    if not cleaned_text:
        return {"answer": "Target website failed to respond or was unreachable.", "source_sentence": "", "cached": False}

    if len(cleaned_text) > 180000:
        chunks = chunk_text(cleaned_text)
        reference_text = map_reduce_summarize(chunks, question)
    else:
        reference_text = cleaned_text

    try:
        response = client.beta.chat.completions.parse(
            model='gpt-4o-mini',
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Source Text:\n{reference_text}\n\nQuestion: {question}"}
            ],
            response_format=ExtractedAnswer,
            temperature=0.0,
        )
        extracted = response.choices.message.parsed
        if extracted:
            data = extracted.model_dump()
            data["cached"] = False
            # Save data back down into cache instantly
            save_to_cache(
                url, question, data["answer"], data["source_sentence"])
            return data
        return {"answer": "Structural processing failure.", "source_sentence": "", "cached": False}
    except Exception as e:
        return {"answer": f"API Process Exception Error: {str(e)}", "source_sentence": "", "cached": False}

# 7. Asynchronous Pipeline Worker Orchestration


async def pipeline_orchestrator(urls: List[str], question: str) -> Dict[str, Any]:
    results = {}
    urls_to_scrape = []

    # Pre-screen URLs through database cache layer to save API expenses
    for url in urls:
        cached_hit = get_cached_result(url, question)
        if cached_hit:
            results[url] = cached_hit
        else:
            urls_to_scrape.append(url)

    if not urls_to_scrape:
        return results

    # Process remaining URLs asynchronously
    async with aiohttp.ClientSession() as session:
        tasks = [async_fetch_and_clean(session, url) for url in urls_to_scrape]
        downloaded_contents = await asyncio.gather(*tasks)

        for url, text_payload in zip(urls_to_scrape, downloaded_contents):
            results[url] = process_single_source(text_payload, question, url)

    return results

# 8. Web Routing Interfaces


@app.post("/api/v1/extract")
async def extract_structured_answers_api(payload: BatchQueryRequest):
    url_strings = [str(u) for u in payload.urls]
    if not url_strings:
        raise HTTPException(
            status_code=400, detail="URL input array cannot be empty.")
    compiled_report = await pipeline_orchestrator(url_strings, payload.question)
    return {
        "status": "success",
        "question_evaluated": payload.question,
        "results": compiled_report
    }


@app.get("/health")
def server_health_check():
    return {"status": "online", "engine": "FastAPI Cache Gateway Core v3.0"}


# --- Resilient Launch Hook for Python 3.14 on Windows ---
if __name__ == "__main__":
    import uvicorn
    print("\n🚀 Spinning up your FastAPI Agent Pipeline Server...")
    print("👉 Live Documentation Interface ready at: http://127.0.0\n")

    # Binding the host to 0.0.0.0 allows requests across both IPv4 and IPv6 streams seamlessly
    uvicorn.run("task1:app", host="0.0.0.0", port=8000, reload=False)
