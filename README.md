# 🧠 NoteMind AI — Subject-Scoped Hybrid RAG & Vector Intelligence

NoteMind AI is an academic study engine that combines **Dual-Engine Subject Classification** (Linear SVM & Multinomial Naive Bayes), **Qdrant Vector Database**, **Hybrid Lexical & Semantic Retrieval** (Dense MiniLM + Sparse TF-IDF), and **Google Gemini LLM** with a modern glassmorphic web interface.

---

## 📋 Prerequisites

- **Python 3.10+** (Virtual environment configured in `./venv`)
- **Google Gemini API Key** (Configured in [`app/.env`](file:///Users/doddajitendra/Desktop/notemind/app/.env))

---

## 🚀 Step-by-Step Execution Guide

### Step 1: Activate the Virtual Environment

Open your terminal in the project root directory and activate the virtual environment:

```bash
cd /Users/doddajitendra/Desktop/notemind
source venv/bin/activate
```

---

### Step 2: (Optional) Train & Evaluate the ML Subject Classifier

Train the dual-engine classifier (Linear SVM + Multinomial Naive Bayes) on the academic Computer Science dataset:

```bash
python app/train_classifier.py
```

**What this does:**
- Trains TF-IDF Vectorizer (1-2 ngrams, 5000 max features) across 5 academic domains:
  - *Operating Systems*
  - *Database Management Systems*
  - *Compiler Design*
  - *Computer Networks*
  - *Data Structures & Algorithms*
- Evaluates both models with **Stratified 5-Fold Cross-Validation** (Accuracy, Precision, Recall, F1, Latency).
- Saves trained models to [`app/models/`](file:///Users/doddajitendra/Desktop/notemind/app/models/).

---

### Step 3: Ingest Documents into Qdrant Vector Database

Index study notes, PDFs, or text documents into the local Qdrant vector database:

```bash
# Ingest bundled sample notes (Operating Systems & DBMS)
python app/ingest.py app/samples/

# Ingest academic PDF document (Compiler Design)
python app/ingest.py app/data.pdf
```

**Options:**
- `--classifier svm` or `--classifier nb`: Select the ML model used to auto-tag chunks.
- `--subject "Operating Systems"`: Manually force an academic subject tag.

---

### Step 4: Run CLI Queries (With Full Execution Trace)

Test the 5-stage RAG pipeline directly from the command line:

```bash
# Query 1: Operating Systems
python app/query.py "What is virtual memory paging?" --verbose

# Query 2: Database Management Systems
python app/query.py "Explain B-tree indexing and normalization" --verbose

# Query 3: Using Naive Bayes classifier
python app/query.py "Explain TCP 3-way handshake and packet flow" --classifier nb --verbose
```

---

### Step 5: Launch the Full-Stack Web Application

Start the FastAPI backend server and serve the interactive web interface:

```bash
python run.py
```

Once started, open your web browser:
- 🌐 **Web Application UI**: [http://localhost:8000](http://localhost:8000)
- 📚 **Swagger API Documentation**: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 🖥️ Web Interface Features

| Tab | Features |
| :--- | :--- |
| 💬 **AI Assistant** | Interactive chat with grounded citations, model selector (SVM vs Naive Bayes), search scope filter, hybrid search toggle, and expandable **Pipeline Execution Trace** cards. |
| 📁 **Knowledge Base** | Drag-and-drop document upload (PDF, TXT, DOCX), quick-load bundled samples, document catalog with chunk counts, subject distribution bars, and vector chunk explorer. |
| 🔬 **Classifier Lab** | Real-time classification workbench comparing SVM vs Naive Bayes predictions, confidence meters, probability distributions, 5-fold CV table, and characteristic vocabulary n-grams. |
| 📊 **Database & Stats** | Live Qdrant status (vector count, 384 dimensions, Cosine metric, storage path) and 5-stage architecture flow diagram. |

---

## 🧪 Step 6: Run Automated Unit & Pipeline Tests

Run the test suite to verify all components (classifier, chunking, retrieval, grounded prompt construction):

```bash
python -m unittest app/test_pipeline.py
```

---

## 📂 Project Directory Structure

```text
notemind/
├── run.py                     # Web server launcher (FastAPI + Uvicorn)
├── qdrant_storage/            # Local embedded Qdrant vector database storage
├── venv/                      # Python virtual environment
└── app/
    ├── .env                   # API keys and pipeline configurations
    ├── server.py              # FastAPI REST backend and static file server
    ├── query.py               # RAG execution pipeline and prompt builder
    ├── retrieval.py           # Scoped Qdrant vector search and TF-IDF hybrid fusion
    ├── classifier.py          # ML Subject Classifier (Linear SVM + Naive Bayes)
    ├── dataset.py             # CS academic subject training dataset
    ├── train_classifier.py    # Classifier training and 5-fold CV evaluation CLI
    ├── ingest.py              # Document parser (PDF/TXT/DOCX), chunker, and embedder
    ├── test_pipeline.py       # Automated test suite
    ├── models/                # Saved classifier weights and metrics
    ├── samples/               # Sample academic notes (OS, DBMS)
    └── static/                # Modern Glassmorphic Web Frontend
        ├── index.html         # Single-page application HTML
        ├── styles.css         # Dark glassmorphic design system
        └── app.js             # Client-side chat, trace, and upload logic
```
# Notemind_AI
