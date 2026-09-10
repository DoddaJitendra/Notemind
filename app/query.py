"""
NoteMind AI — Subject-Scoped Hybrid RAG Query Pipeline
Pipeline Flow:
    1. User Query
    2. TF-IDF Vectorization
    3. Subject Classification (SVM / Naive Bayes)
    4. Scoped Vector Search in Qdrant (filtered by subject)
    5. Hybrid (Dense Semantic + Sparse TF-IDF) Reranking
    6. Grounded Prompt Construction
    7. Gemini Generation

Usage:
    python app/query.py "What is virtual memory paging?"
    python app/query.py "Explain B-tree indexing in databases" --classifier nb --verbose
"""

from __future__ import annotations
import os
import sys
import argparse
import textwrap
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
load_dotenv()

if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent.parent))

from sentence_transformers import SentenceTransformer
from google import genai

try:
    from app.classifier import SubjectClassifier
    from app.retrieval import HybridScopedRetriever, create_qdrant_client
except ImportError:
    from classifier import SubjectClassifier
    from retrieval import HybridScopedRetriever, create_qdrant_client


QDRANT_HOST     = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT     = int(os.getenv("QDRANT_PORT", 6333))
STORAGE_PATH    = os.getenv("QDRANT_STORAGE_PATH", "./qdrant_storage")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "notemind")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GEMINI_API_KEY  = os.getenv("GEMINI_API_KEY", "")          
GEMINI_MODEL    = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
TOP_K           = int(os.getenv("TOP_K", 5))
MIN_SCORE       = float(os.getenv("MIN_SCORE", 0.25))       


SYSTEM_PROMPT = """You are NoteMind AI, an intelligent academic assistant.
Answer the user's question using ONLY the context passages provided below.
Each context passage includes its source file and classified academic subject.
If the context does not contain enough information to answer, say so clearly
instead of fabricating facts.
Be concise, mathematically/technically precise, and cite the relevant source filenames."""


def build_grounded_prompt(
    query: str,
    chunks: list[dict],
    classification: dict,
) -> str:
    """
    Format retrieved chunks with metadata and citations into grounded LLM prompt.
    """
    if not chunks:
        context_block = "[No relevant context found in your notes for this subject.]"
    else:
        parts = []
        for i, c in enumerate(chunks, 1):
            source = c.get("source", "unknown")
            subject = c.get("subject", "General")
            score = c.get("score", 0.0)
            text = c.get("text", "")
            parts.append(
                f"[{i}] (Source: {source} | Subject: {subject} | Relevance Score: {score:.3f})\n{text}"
            )
        context_block = "\n\n".join(parts)

    predicted_subject = classification.get("subject", "General")
    confidence = classification.get("confidence", 0.0)
    model_name = classification.get("model", "SVM")

    return textwrap.dedent(f"""
        {SYSTEM_PROMPT}

        ---
        DETECTED SUBJECT DOMAIN: {predicted_subject} (confidence: {confidence:.1%}, classified by {model_name})

        ---
        CONTEXT PASSAGES:
        {context_block}

        ---
        STUDENT QUESTION:
        {query}

        ANSWER:
    """).strip()


def generate_answer(prompt: str) -> str:
    """Generate answer from Gemini API."""
    if not GEMINI_API_KEY:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Please set it in .env or export it."
        )
    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )
    return response.text.strip()


def execute_pipeline(
    query: str,
    retriever: HybridScopedRetriever,
    classifier_model: Literal["svm", "nb"] = "svm",
    subject_override: str | None = None,
    use_hybrid: bool = True,
    top_k: int = TOP_K,
    min_score: float = MIN_SCORE,
    verbose: bool = False,
) -> dict:
    """
    Run end-to-end multi-stage pipeline:
        1. Classify query (SVM / NB)
        2. Filtered scoped search in Qdrant
        3. Hybrid dense + sparse reranking
        4. Gemini answer generation
    """
    if verbose:
        print("\n" + "=" * 65)
        print("           NOTEMIND AI — PIPELINE EXECUTION TRACE")
        print("=" * 65)
        print(f"[Stage 1: User Query] \"{query}\"")

    # Step 1-3: Scoped Hybrid Retrieval
    retrieval_output = retriever.retrieve(
        query=query,
        top_k=top_k,
        min_score=min_score,
        model_type=classifier_model,
        subject_override=subject_override,
        use_hybrid=use_hybrid,
        verbose=verbose,
    )

    chunks = retrieval_output["chunks"]
    cls_info = retrieval_output["classification"]

    if verbose:
        print(f"\n[Stage 2: Subject Classification]")
        print(f"  • Model Used : {cls_info.get('model')}")
        print(f"  • Predicted  : {cls_info.get('subject')} (Confidence: {cls_info.get('confidence'):.2%})")
        if cls_info.get("probabilities"):
            top_probs = sorted(
                cls_info["probabilities"].items(), key=lambda x: x[1], reverse=True
            )[:3]
            prob_str = ", ".join([f"{k}: {v:.1%}" for k, v in top_probs])
            print(f"  • Top Classes: {prob_str}")

        print(f"\n[Stage 3: Scoped Hybrid Retrieval]")
        scope_str = retrieval_output.get('scoped_subject') or 'Global (All Subjects)'
        print(f"  • Search Scope : {scope_str}")
        if retrieval_output.get("fallback_triggered"):
            print(f"  • Note         : Scoped filter yielded 0 hits; gracefully fell back to global corpus.")
        print(f"  • Chunks Found : {len(chunks)}")
        for idx, c in enumerate(chunks, 1):
            dense_s = c.get("dense_score", 0.0)
            sparse_s = c.get("sparse_score", 0.0)
            fused_s = c.get("fused_score", c.get("score", 0.0))
            preview = c["text"][:75].replace("\n", " ")
            print(f"    [{idx}] Fused: {fused_s:.3f} (Dense: {dense_s:.3f}, Sparse: {sparse_s:.3f}) | [{c.get('subject')}] {c.get('source')} › {preview}…")

    # Step 4: Prompt Construction
    prompt = build_grounded_prompt(query, chunks, cls_info)

    if verbose:
        print(f"\n[Stage 4: Grounded Prompt Construction]")
        print(f"  • Prompt Length: {len(prompt)} characters")

    # Step 5: Generation
    if verbose:
        print(f"\n[Stage 5: Gemini LLM Generation ({GEMINI_MODEL})]")
    
    answer = generate_answer(prompt)

    return {
        "query": query,
        "answer": answer,
        "classification": cls_info,
        "chunks": chunks,
        "retrieval_output": retrieval_output,
        "prompt": prompt,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NoteMind AI — Subject-Scoped Hybrid RAG with SVM/NB and Gemini"
    )
    parser.add_argument("question", type=str, help="Your academic question")
    parser.add_argument(
        "--classifier",
        choices=["svm", "nb"],
        default="svm",
        help="Classifier model for query subject prediction (default: svm)",
    )
    parser.add_argument(
        "--subject",
        type=str,
        default=None,
        help="Manually override subject category filter (e.g., 'Operating Systems', 'DBMS')",
    )
    parser.add_argument(
        "--no-hybrid",
        action="store_true",
        help="Disable TF-IDF sparse lexical reranking (dense only)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K,
        help=f"Number of chunks to retrieve (default: {TOP_K})",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=MIN_SCORE,
        help=f"Minimum similarity score threshold (default: {MIN_SCORE})",
    )
    parser.add_argument(
        "--collection",
        default=COLLECTION_NAME,
        help=f"Qdrant collection name (default: {COLLECTION_NAME})",
    )
    parser.add_argument(
        "--storage-path",
        type=Path,
        default=Path(STORAGE_PATH),
        help=f"Local Qdrant storage path (default: {STORAGE_PATH})",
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
        "--verbose", "-v",
        action="store_true",
        help="Print detailed execution trace across all pipeline stages",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not GEMINI_API_KEY:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Export it or configure in .env:\n"
            "  export GEMINI_API_KEY=your_key_here"
        )

    # Initialize components
    classifier = SubjectClassifier.load_or_train()
    embed_model = SentenceTransformer(EMBEDDING_MODEL)
    qdrant_client = create_qdrant_client(
        host=args.host,
        port=args.port,
        storage_path=args.storage_path,
    )

    retriever = HybridScopedRetriever(
        embed_model=embed_model,
        classifier=classifier,
        qdrant_client=qdrant_client,
        collection_name=args.collection,
    )

    result = execute_pipeline(
        query=args.question,
        retriever=retriever,
        classifier_model=args.classifier,
        subject_override=args.subject,
        use_hybrid=not args.no_hybrid,
        top_k=args.top_k,
        min_score=args.min_score,
        verbose=args.verbose,
    )

    print("\n" + "=" * 65)
    print("ANSWER:")
    print("=" * 65)
    print(result["answer"])
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()