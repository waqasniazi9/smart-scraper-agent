# 🤖 Smart Scraper & Summarizer Agent

A zero-hallucination data extraction desktop application built with Python. It uses an anti-blocking web scraper proxy, an open-source parsing interface, and OpenAI Structured Outputs to extract literal factual data from any URL with matching text evidence proofs.

## 🛠️ Tech Stack & Features

- **Frontend Dashboard:** Streamlit UI Components
- **Core Engine:** OpenAI GPT-4o-Mini (`client.beta.chat.completions.parse`)
- **Scraping Layer:** Jina AI Reader Proxy & BeautifulSoup Fallback (Bypasses Firewall Botblocks)
- **Export Utility:** Pandas Excel Data compilation outstream
- **Anti-Hallucination:** Strictly bounded Zero-Temperature context prompt matching

## 🚀 Setup & Local Execution

1. Clone or download this repository files into a directory.
2. Install the necessary system library packages:

   ```bash
   pip install -r requirements.txt
   ```

3. Set your OpenAI API key locally before running the app:

   ```bash
   set OPENAI_API_KEY=your-openai-api-key
   ```

   On PowerShell, you can also use `$env:OPENAI_API_KEY="your-openai-api-key"`.

4. Run the application from your console workspace:

   ```bash
   python -m streamlit run final_scraper.py
   ```

5. Access the interface screen inside your web browser at: `http://localhost:8501`
