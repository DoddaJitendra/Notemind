"""
NoteMind AI — Query Pipeline
Retrieval:  Qdrant (cosine similarity, MiniLM embeddings)
Generation: Gemini (google-generativeai)

Usage:
    python query.py "What is the difference between supervised and unsupervised learning?"

    # adjust how many chunks are retrieved
    python query.py "Explain transformers" --top-k 8
"""

from dotenv import load_dotenv
load_dotenv()
import os
import argparse
import textwrap

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from google import genai
from qdrant_client.models import Filter


# ─────────────────────────────────────────────
# Configuration  (override via env or CLI)
# ─────────────────────────────────────────────

QDRANT_HOST     = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT     = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "notemind")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GEMINI_API_KEY  = os.getenv("GEMINI_API_KEY", "")          # required
GEMINI_MODEL    = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
TOP_K           = int(os.getenv("TOP_K", 5))
MIN_SCORE       = float(os.getenv("MIN_SCORE", 0.3))       # discard low-relevance chunks


# ─────────────────────────────────────────────
# Retrieval
# ─────────────────────────────────────────────

def retrieve(query: str,
             model: SentenceTransformer,
             client: QdrantClient,
             top_k: int = TOP_K,
             min_score: float = MIN_SCORE) -> list[dict]:
    """
    Embed the query and return the top-k most similar chunks from Qdrant.
    Each result is a dict: {text, source, chunk_index, score}
    """
    query_vector = model.encode(query, convert_to_numpy=True).tolist()

    results = client.query_points(
    collection_name=COLLECTION_NAME,
    query=query_vector,
    limit=top_k,
    score_threshold=min_score,
    with_payload=True,
    )
    hits = results.points

    results = []
    for hit in hits:
        results.append({
            "text":        hit.payload.get("text", ""),
            "source":      hit.payload.get("source", "unknown"),
            "chunk_index": hit.payload.get("chunk_index", -1),
            "score":       round(hit.score, 4),
        })

    return results


# ─────────────────────────────────────────────
# Prompt Construction
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are NoteMind AI, a helpful academic assistant.
Answer the user's question using ONLY the context passages provided below.
If the context does not contain enough information to answer, say so clearly
instead of making something up.
Be concise, accurate, and cite the source filename when relevant."""


def build_prompt(query: str, chunks: list[dict]) -> str:
    if not chunks:
        context_block = "[No relevant context found in your notes.]"
    else:
        parts = []
        for i, c in enumerate(chunks, 1):
            parts.append(
                f"[{i}] (source: {c['source']}, score: {c['score']})\n{c['text']}"
            )
        context_block = "\n\n".join(parts)

    return textwrap.dedent(f"""
        {SYSTEM_PROMPT}

        ---
        CONTEXT:
        {context_block}

        ---
        QUESTION:
        {query}

        ANSWER:
    """).strip()


# ─────────────────────────────────────────────
# Generation
# ─────────────────────────────────────────────

def generate(prompt: str) -> str:
    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )
    return response.text.strip()

# ─────────────────────────────────────────────
# Full RAG Query
# ─────────────────────────────────────────────

def rag_query(query: str,
              embed_model: SentenceTransformer,
              qdrant: QdrantClient,
              top_k: int = TOP_K,
              verbose: bool = False) -> str:
    """
    End-to-end RAG:
        query → embed → retrieve → build prompt → generate → return answer
    """
    # 1. Retrieve
    chunks = retrieve(query, embed_model, qdrant, top_k=top_k)

    if verbose:
        print(f"\n[retrieve] {len(chunks)} chunks returned:")
        for c in chunks:
            preview = c["text"][:80].replace("\n", " ")
            print(f"  [{c['score']}] {c['source']} › {preview}…")

    # 2. Build prompt
    prompt = build_prompt(query, chunks)

    if verbose:
        print("\n[prompt]\n" + "─" * 60)
        print(prompt)
        print("─" * 60)

    # 3. Generate
    answer = generate(prompt)
    return answer


# ─────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NoteMind AI — query your notes with RAG + Gemini"
    )
    parser.add_argument("question", type=str, help="Your question")
    parser.add_argument(
        "--top-k", type=int, default=TOP_K,
        help=f"Number of chunks to retrieve (default: {TOP_K})"
    )
    parser.add_argument(
        "--min-score", type=float, default=MIN_SCORE,
        help=f"Minimum similarity score to include a chunk (default: {MIN_SCORE})"
    )
    parser.add_argument(
        "--collection", default=COLLECTION_NAME,
        help=f"Qdrant collection to search (default: {COLLECTION_NAME})"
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
        "--verbose", "-v", action="store_true",
        help="Print retrieved chunks and the full prompt"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Validate API key
    if not GEMINI_API_KEY:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Export it before running:\n"
            "  export GEMINI_API_KEY=your_key_here"
        )
    

    # Override globals from CLI
    global COLLECTION_NAME, TOP_K, MIN_SCORE
    COLLECTION_NAME = args.collection
    TOP_K           = args.top_k
    MIN_SCORE       = args.min_score

    print(f"[init] Loading embedding model: {EMBEDDING_MODEL}")
    embed_model = SentenceTransformer(EMBEDDING_MODEL)

    print(f"[init] Connecting to Qdrant at {args.host}:{args.port}")
    qdrant = QdrantClient(host=args.host, port=args.port)

    print(f"\n[query] {args.question}\n")
    answer = rag_query(
        query=args.question,
        embed_model=embed_model,
        qdrant=qdrant,
        top_k=args.top_k,
        verbose=args.verbose,
    )

    print("=" * 60)
    print(answer)
    print("=" * 60)


if __name__ == "__main__":
    main()