"""
NoteMind AI — Document Ingestion Pipeline
Supports: PDF, TXT, DOCX
Chunking:  Sentence-based
Embedding: MiniLM (sentence-transformers)
Storage:   Qdrant
"""

from dotenv import load_dotenv
load_dotenv()
import os
import uuid
import argparse
from pathlib import Path

# --- Text extraction ---
import fitz                         # PyMuPDF  (pip install pymupdf)
import docx                         # python-docx
import nltk                         # sentence tokeniser
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
from nltk.tokenize import sent_tokenize

# --- Embedding ---
from sentence_transformers import SentenceTransformer

# --- Qdrant ---
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
)


# ─────────────────────────────────────────────
# Configuration  (override via env or CLI)
# ─────────────────────────────────────────────

QDRANT_HOST       = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT       = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME   = os.getenv("QDRANT_COLLECTION", "notemind")
EMBEDDING_MODEL   = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
VECTOR_DIM        = 384          # MiniLM-L6-v2 output dimension

# Sentence-based chunking controls
SENTENCES_PER_CHUNK = int(os.getenv("SENTENCES_PER_CHUNK", 5))
SENTENCE_OVERLAP    = int(os.getenv("SENTENCE_OVERLAP", 1))   # sentences shared between chunks


# ─────────────────────────────────────────────
# Text Extraction
# ─────────────────────────────────────────────

def extract_text_pdf(path: Path) -> str:
    doc = fitz.open(str(path))
    return "\n".join(page.get_text() for page in doc)


def extract_text_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def extract_text_docx(path: Path) -> str:
    doc = docx.Document(str(path))
    return "\n".join(para.text for para in doc.paragraphs)


EXTRACTORS = {
    ".pdf":  extract_text_pdf,
    ".txt":  extract_text_txt,
    ".docx": extract_text_docx,
}


def extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext not in EXTRACTORS:
        raise ValueError(f"Unsupported file type: {ext}")
    return EXTRACTORS[ext](path)


# ─────────────────────────────────────────────
# Sentence-Based Chunking
# ─────────────────────────────────────────────

def chunk_sentences(text: str,
                    sentences_per_chunk: int = SENTENCES_PER_CHUNK,
                    overlap: int = SENTENCE_OVERLAP) -> list[str]:
    """
    Split text into overlapping sentence windows.

    Example with sentences_per_chunk=3, overlap=1:
        [S1 S2 S3], [S3 S4 S5], [S5 S6 S7], …
    """
    sentences = sent_tokenize(text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    step = max(1, sentences_per_chunk - overlap)
    i = 0
    while i < len(sentences):
        window = sentences[i : i + sentences_per_chunk]
        chunks.append(" ".join(window))
        i += step

    return chunks


# ─────────────────────────────────────────────
# Qdrant Helpers
# ─────────────────────────────────────────────

def get_or_create_collection(client: QdrantClient, name: str, dim: int) -> None:
    existing = {c.name for c in client.get_collections().collections}
    if name not in existing:
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        print(f"[qdrant] Created collection '{name}'.")
    else:
        print(f"[qdrant] Using existing collection '{name}'.")


def upsert_chunks(client: QdrantClient,
                  collection: str,
                  chunks: list[str],
                  embeddings,          # np.ndarray shape (N, dim)
                  metadata: dict) -> None:
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=embeddings[i].tolist(),
            payload={
                "text":       chunk,
                "chunk_index": i,
                **metadata,
            },
        )
        for i, chunk in enumerate(chunks)
    ]
    client.upsert(collection_name=collection, points=points)


# ─────────────────────────────────────────────
# Main Ingestion Logic
# ─────────────────────────────────────────────

def ingest_file(path: Path,
                model: SentenceTransformer,
                client: QdrantClient) -> None:
    print(f"\n[ingest] Processing: {path.name}")

    # 1. Extract
    text = extract_text(path)
    if not text.strip():
        print(f"  [warn] No text extracted from {path.name}, skipping.")
        return

    # 2. Chunk
    chunks = chunk_sentences(text)
    print(f"  [chunk] {len(chunks)} chunks (window={SENTENCES_PER_CHUNK}, overlap={SENTENCE_OVERLAP})")

    # 3. Embed
    embeddings = model.encode(chunks, show_progress_bar=False, convert_to_numpy=True)
    print(f"  [embed] Embedded {len(embeddings)} chunks → dim {embeddings.shape[1]}")

    # 4. Upsert
    metadata = {
        "source":    path.name,
        "file_type": path.suffix.lower().lstrip("."),
    }
    upsert_chunks(client, COLLECTION_NAME, chunks, embeddings, metadata)
    print(f"  [qdrant] Upserted {len(chunks)} points.")


def ingest_path(target: Path,
                model: SentenceTransformer,
                client: QdrantClient) -> None:
    """Accept a single file or a directory."""
    if target.is_file():
        files = [target]
    elif target.is_dir():
        files = [
            f for f in target.rglob("*")
            if f.suffix.lower() in EXTRACTORS
        ]
    else:
        raise FileNotFoundError(f"Path not found: {target}")

    if not files:
        print("[warn] No supported files found.")
        return

    for f in files:
        try:
            ingest_file(f, model, client)
        except Exception as e:
            print(f"  [error] Failed to process {f.name}: {e}")


# ─────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NoteMind AI — ingest documents into Qdrant"
    )
    parser.add_argument(
        "path",
        type=Path,
        help="File or directory to ingest (PDF / TXT / DOCX)",
    )
    parser.add_argument(
        "--host", default=QDRANT_HOST,
        help=f"Qdrant host (default: {QDRANT_HOST})"
    )
    parser.add_argument(
        "--port", type=int, default=QDRANT_PORT,
        help=f"Qdrant port (default: {QDRANT_PORT})"
    )
    parser.add_argument(
        "--collection", default=COLLECTION_NAME,
        help=f"Qdrant collection name (default: {COLLECTION_NAME})"
    )
    parser.add_argument(
        "--sentences", type=int, default=SENTENCES_PER_CHUNK,
        help=f"Sentences per chunk (default: {SENTENCES_PER_CHUNK})"
    )
    parser.add_argument(
        "--overlap", type=int, default=SENTENCE_OVERLAP,
        help=f"Overlapping sentences between chunks (default: {SENTENCE_OVERLAP})"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Apply CLI overrides
    global SENTENCES_PER_CHUNK, SENTENCE_OVERLAP, COLLECTION_NAME
    SENTENCES_PER_CHUNK = args.sentences
    SENTENCE_OVERLAP    = args.overlap
    COLLECTION_NAME     = args.collection

    print(f"[init] Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print(f"[init] Connecting to Qdrant at {args.host}:{args.port}")
    client = QdrantClient(host=args.host, port=args.port)
    get_or_create_collection(client, COLLECTION_NAME, VECTOR_DIM)

    ingest_path(args.path, model, client)
    print("\n[done] Ingestion complete.")


if __name__ == "__main__":
    main()