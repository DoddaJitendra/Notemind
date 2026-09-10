"""
NoteMind AI — Document Ingestion Pipeline with Automatic Subject Classification
Supports: PDF, TXT, DOCX
Chunking:  Sentence-based
Classification: TF-IDF + SVM / Naive Bayes (Subject labeling: OS, DBMS, CN, DSA, Compiler Design)
Embedding: MiniLM (sentence-transformers)
Storage:   Qdrant (Local disk ./qdrant_storage or remote host)
"""

from __future__ import annotations
import os
import sys
import uuid
import argparse
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
load_dotenv()

if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent.parent))

import fitz                         
import docx                        
import nltk                        
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
from nltk.tokenize import sent_tokenize

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
)

try:
    from app.classifier import SubjectClassifier
    from app.retrieval import create_qdrant_client
except ImportError:
    from classifier import SubjectClassifier
    from retrieval import create_qdrant_client


QDRANT_HOST         = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT         = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME     = os.getenv("QDRANT_COLLECTION", "notemind")
EMBEDDING_MODEL     = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
VECTOR_DIM          = 384         
STORAGE_PATH        = os.getenv("QDRANT_STORAGE_PATH", "./qdrant_storage")

SENTENCES_PER_CHUNK = int(os.getenv("SENTENCES_PER_CHUNK", 5))
SENTENCE_OVERLAP    = int(os.getenv("SENTENCE_OVERLAP", 1))   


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


def chunk_sentences(
    text: str,
    sentences_per_chunk: int = SENTENCES_PER_CHUNK,
    overlap: int = SENTENCE_OVERLAP,
) -> list[str]:
    """
    Split text into overlapping sentence windows.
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


def get_or_create_collection(client: QdrantClient, name: str, dim: int) -> None:
    try:
        existing = {c.name for c in client.get_collections().collections}
    except Exception:
        existing = set()

    if name not in existing:
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        print(f"[qdrant] Created collection '{name}'.")
    else:
        print(f"[qdrant] Using existing collection '{name}'.")


def upsert_chunks_with_subjects(
    client: QdrantClient,
    collection: str,
    chunks: list[str],
    embeddings,  # np.ndarray shape (N, dim)
    classifications: list[dict],
    base_metadata: dict,
) -> None:
    points = []
    for i, chunk in enumerate(chunks):
        cls_info = classifications[i] if i < len(classifications) else {}
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=embeddings[i].tolist(),
            payload={
                "text": chunk,
                "chunk_index": i,
                "subject": cls_info.get("subject", "General"),
                "subject_confidence": cls_info.get("confidence", 1.0),
                "classifier_model": cls_info.get("model", "manual"),
                **base_metadata,
            },
        )
        points.append(point)

    client.upsert(collection_name=collection, points=points)


def ingest_file(
    path: Path,
    embed_model: SentenceTransformer,
    classifier: SubjectClassifier,
    client: QdrantClient,
    classifier_model: Literal["svm", "nb"] = "svm",
    subject_override: str | None = None,
) -> None:
    print(f"\n[ingest] Processing: {path.name}")

    # 1. Extract
    text = extract_text(path)
    if not text.strip():
        print(f"  [warn] No text extracted from {path.name}, skipping.")
        return

    # 2. Chunk
    chunks = chunk_sentences(text)
    print(f"  [chunk] {len(chunks)} chunks (window={SENTENCES_PER_CHUNK}, overlap={SENTENCE_OVERLAP})")
    if not chunks:
        return

    # 3. Classify Chunks (Ingestion-time Subject Tagging)
    if subject_override:
        print(f"  [classify] Manual subject override: '{subject_override}'")
        classifications = [
            {"subject": subject_override, "confidence": 1.0, "model": "manual"}
            for _ in chunks
        ]
    else:
        print(f"  [classify] Auto-tagging {len(chunks)} chunks with {classifier_model.upper()} classifier...")
        classifications = classifier.predict_batch(chunks, model_type=classifier_model)
        
        # Summary distribution of predicted subjects
        subj_counts: dict[str, int] = {}
        for c in classifications:
            subj_counts[c["subject"]] = subj_counts.get(c["subject"], 0) + 1
        for s, count in sorted(subj_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"    ↳ {s}: {count} chunks")

    # 4. Embed
    embeddings = embed_model.encode(chunks, show_progress_bar=False, convert_to_numpy=True)
    print(f"  [embed] Embedded {len(embeddings)} chunks → dim {embeddings.shape[1]}")

    # 5. Upsert to Qdrant with subject metadata
    metadata = {
        "source": path.name,
        "file_type": path.suffix.lower().lstrip("."),
    }
    upsert_chunks_with_subjects(
        client=client,
        collection=COLLECTION_NAME,
        chunks=chunks,
        embeddings=embeddings,
        classifications=classifications,
        base_metadata=metadata,
    )
    print(f"  [qdrant] Upserted {len(chunks)} points with subject tags.")


def ingest_path(
    target: Path,
    embed_model: SentenceTransformer,
    classifier: SubjectClassifier,
    client: QdrantClient,
    classifier_model: Literal["svm", "nb"] = "svm",
    subject_override: str | None = None,
) -> None:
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
            ingest_file(
                path=f,
                embed_model=embed_model,
                classifier=classifier,
                client=client,
                classifier_model=classifier_model,
                subject_override=subject_override,
            )
        except Exception as e:
            print(f"  [error] Failed to process {f.name}: {e}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NoteMind AI — ingest documents into Qdrant with Automatic Subject Classification"
    )
    parser.add_argument(
        "path",
        type=Path,
        help="File or directory to ingest (PDF / TXT / DOCX)",
    )
    parser.add_argument(
        "--classifier",
        choices=["svm", "nb"],
        default="svm",
        help="Classifier model to use for chunk tagging (default: svm)",
    )
    parser.add_argument(
        "--subject",
        type=str,
        default=None,
        help="Manual subject override for all chunks in this document",
    )
    parser.add_argument(
        "--host",
        default=QDRANT_HOST,
        help=f"Qdrant host (default: {QDRANT_HOST})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=QDRANT_PORT,
        help=f"Qdrant port (default: {QDRANT_PORT})",
    )
    parser.add_argument(
        "--storage-path",
        type=Path,
        default=Path(STORAGE_PATH),
        help=f"Local Qdrant storage path (default: {STORAGE_PATH})",
    )
    parser.add_argument(
        "--collection",
        default=COLLECTION_NAME,
        help=f"Qdrant collection name (default: {COLLECTION_NAME})",
    )
    parser.add_argument(
        "--sentences",
        type=int,
        default=SENTENCES_PER_CHUNK,
        help=f"Sentences per chunk (default: {SENTENCES_PER_CHUNK})",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=SENTENCE_OVERLAP,
        help=f"Overlapping sentences between chunks (default: {SENTENCE_OVERLAP})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    global SENTENCES_PER_CHUNK, SENTENCE_OVERLAP, COLLECTION_NAME
    SENTENCES_PER_CHUNK = args.sentences
    SENTENCE_OVERLAP = args.overlap
    COLLECTION_NAME = args.collection

    print(f"[init] Loading embedding model: {EMBEDDING_MODEL}")
    embed_model = SentenceTransformer(EMBEDDING_MODEL)

    print(f"[init] Loading Subject Classifier (SVM / Naive Bayes)...")
    classifier = SubjectClassifier.load_or_train()

    print(f"[init] Initializing Qdrant connection...")
    client = create_qdrant_client(
        host=args.host,
        port=args.port,
        storage_path=args.storage_path,
    )
    get_or_create_collection(client, COLLECTION_NAME, VECTOR_DIM)

    ingest_path(
        target=args.path,
        embed_model=embed_model,
        classifier=classifier,
        client=client,
        classifier_model=args.classifier,
        subject_override=args.subject,
    )
    print("\n[done] Ingestion complete.")


if __name__ == "__main__":
    main()