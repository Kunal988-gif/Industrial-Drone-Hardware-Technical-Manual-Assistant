# AeroVantage X9 Industrial Drone Technical Manual RAG Assistant

A modular, strictly grounded Retrieval-Augmented Generation (RAG) system for **Project 3: Industrial Drone & Hardware Technical Manual Assistant**, built over the 50-page manual [`data/aerovantage_x9_drone_manual_50p.pdf`](data/aerovantage_x9_drone_manual_50p.pdf).

---

## Architecture & Boilerplate-Resilient Retrieval

The 50-page `aerovantage_x9_drone_manual_50p.pdf` corpus repeats module titles and generic procedural boilerplate across Chapters 1–5 (Modules 1.0–50.0), while specific quantitative limits and diagnostic codes appear on targeted pages (e.g., Page 12 LED blink codes, Page 29 6S LiPo voltage thresholds & RTH, and Page 44 maximum sustained wind speed).

To prevent boilerplate from drowning out technical specifications:

1. **Boilerplate-Normalized, Section-Aware Chunking (`aerovantage_rag/ingestion.py`)**
   - Strips repetitive running headers/footers (`Official Reference Corpus`, `Document Page X of 50`, `Confidential Assessment Corpus - Do Not Distribute`) before embedding.
   - Splits on explicit `SECTION X.Y:` / numbered section boundaries and separates `Operational Compliance Note` blocks so technical clauses stay self-contained.
   - Assigns deterministic chunk IDs (`page_XX_chunk_YY`) and metadata (`page`, `chapter`, `module`, `section`, `is_boilerplate`).

2. **Persistent Vector Indexing (`aerovantage_rag/vectorstore.py`)**
   - Uses `chromadb.PersistentClient` with cosine distance (`hnsw:space="cosine"`) and `langchain-chroma`.
   - Tracks PDF SHA-256, embedding model, and chunking parameters in `index_manifest.json` for idempotent index reuse.

3. **Hybrid Cosine + MMR + TF-IDF Retrieval (`aerovantage_rag/retriever.py`)**
   - Combines ChromaDB cosine similarity + **Maximal Marginal Relevance (MMR)** diversity (`FETCH_K=25`, `MMR_LAMBDA=0.65`, `TOP_K=5`) with in-memory **TF-IDF** lexical scoring.
   - Because boilerplate terms appear on nearly every page, TF-IDF naturally down-weights repetitive words and boosts rare technical terms (`ERR_IMU_MAG_07`, `3.45`, `LiPo`, `38 knots`).
   - Enforces a minimum relevance gate (`MIN_RELEVANCE_SCORE`) so unrelated queries short-circuit immediately to `[not found]`.

4. **Strict Grounded Generation & Citation Verification (`aerovantage_rag/generator.py`)**
   - Uses `ChatGoogleGenerativeAI` (`temperature=0.0`) with structured JSON schema output (`answer`, `cited_chunk_ids`).
   - Rejects answers derived only from boilerplate or lacking verified retrieved citations, returning the exact contract:
     ```python
     {"answer": "[not found]", "sources": []}
     ```

---

## Project Structure

```text
.
├── aerovantage_rag/
│   ├── __init__.py       # Package exports
│   ├── config.py         # .env loading & Settings (GOOGLE_API_KEY / GEMINI_API_KEY fallback)
│   ├── embeddings.py     # GoogleGenerativeAIEmbeddings & optional SentenceTransformer local provider
│   ├── generator.py      # Strictly grounded ChatGoogleGenerativeAI answer generator
│   ├── ingestion.py      # pypdf extraction, header/footer stripping, section-aware chunking
│   ├── pipeline.py       # RAGPipeline & required answer(question: str) -> dict contract
│   ├── retriever.py      # Hybrid Chroma MMR + cosine + TF-IDF retriever
│   └── vectorstore.py    # ChromaDB PersistentClient & manifest-checked indexing
├── data/
│   └── aerovantage_x9_drone_manual_50p.pdf
├── tests/
│   └── test_rag.py       # Automated unittest suite
├── main.py               # CLI entrypoint (ingest, ask, interactive, inspect-chunks)
├── pipeline.py           # Top-level re-export of answer(question)
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set your Gemini API key:
   ```env
   GOOGLE_API_KEY=your_actual_api_key
   ```
   (`GEMINI_API_KEY` is also checked automatically as a fallback if `GOOGLE_API_KEY` is unset. To use local embeddings instead of Gemini embeddings, set `EMBEDDING_PROVIDER=local`.)

---

## Usage

### Python API Contract

```python
from pipeline import answer
# or: from aerovantage_rag.pipeline import answer

res = answer("What is the certified maximum sustained wind speed for the AeroVantage X9?")
print(res)
# {
#   "answer": "The AeroVantage X9 is certified for safe industrial flight operations in maximum sustained wind speeds of 38 knots (equivalent to 70 km/h or 19.5 m/s). Operations must be aborted immediately if wind gusts exceed this certified limit.",
#   "sources": ["page_44_chunk_01"]
# }

missing = answer("What is the payload mounting bolt torque in Nm?")
print(missing)
# {"answer": "[not found]", "sources": []}
```

### CLI

- **Build / refresh the ChromaDB index:**
  ```bash
  python3 main.py ingest --rebuild
  ```
- **Ask a single question:**
  ```bash
  python3 main.py ask "What does 3 rapid red flashes followed by 2 solid amber flashes indicate?"
  ```
- **Interactive Q&A mode:**
  ```bash
  python3 main.py interactive
  ```
- **Inspect parsed non-boilerplate chunks (no API key required):**
  ```bash
  python3 main.py inspect-chunks --non-boilerplate
  ```

---

## Running Tests

Run the automated test suite (no external API key required):

```bash
python3 -m unittest discover -s tests -v
```
