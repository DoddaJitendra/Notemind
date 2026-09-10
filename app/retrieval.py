"""
NoteMind AI — Hybrid Scoped Retrieval Engine

Pipeline Flow:
1. Query Classification: TF-IDF + SVM/NB classifier predicts subject category (e.g. Operating Systems).
2. Scoped Vector Search: Qdrant vector search filtered to payload.subject == predicted_subject.
3. Sparse Lexical Scoring: TF-IDF cosine similarity on candidate chunks.
4. Hybrid Rank Fusion: Combines dense semantic similarity + sparse lexical score (RRF / Weighted).
5. Grounded Context Formation: Passes scoped top-k chunks to generation layer.
"""

from __future__ import annotations
import os
import sys
from pathlib import Path
from typing import Literal, Any

if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchValue,
    Distance,
    VectorParams,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from app.classifier import SubjectClassifier
except ImportError:
    from classifier import SubjectClassifier


def create_qdrant_client(
    host: str = "localhost",
    port: int = 6333,
    storage_path: str | Path | None = "./qdrant_storage",
) -> QdrantClient:
    """
    Connect to Qdrant server if available, otherwise seamlessly fall back to local disk storage.
    """
    # 1. Try connecting to remote host if specified
    if host and host != "local":
        try:
            client = QdrantClient(host=host, port=port, timeout=1.5)
            # test connectivity
            client.get_collections()
            return client
        except Exception:
            pass

    # 2. Fall back to local embedded storage
    if storage_path:
        local_dir = Path(storage_path)
        local_dir.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(local_dir))

    # 3. In-memory fallback
    return QdrantClient(":memory:")


class HybridScopedRetriever:
    """
    Multi-stage retriever combining subject classification, scoped vector search, and hybrid ranking.
    """

    def __init__(
        self,
        embed_model: SentenceTransformer | str = "sentence-transformers/all-MiniLM-L6-v2",
        classifier: SubjectClassifier | None = None,
        qdrant_client: QdrantClient | None = None,
        collection_name: str = "notemind",
        confidence_threshold: float = 0.35,
        hybrid_alpha: float = 0.65,  # 0.65 dense + 0.35 sparse
    ):
        if isinstance(embed_model, str):
            self.embed_model = SentenceTransformer(embed_model)
        else:
            self.embed_model = embed_model

        self.classifier = classifier or SubjectClassifier.load_or_train()
        self.qdrant = qdrant_client or create_qdrant_client()
        self.collection_name = collection_name
        self.confidence_threshold = confidence_threshold
        self.hybrid_alpha = hybrid_alpha

    def classify_query(
        self,
        query: str,
        model_type: Literal["svm", "nb", "naive_bayes"] = "svm",
    ) -> dict[str, Any]:
        """
        Classify incoming user query into an academic subject domain.
        """
        return self.classifier.predict(query, model_type=model_type)

    def _dense_vector_search(
        self,
        query_vector: list[float],
        subject_filter: str | None,
        top_k: int,
        min_score: float,
    ) -> list[dict[str, Any]]:
        """
        Query Qdrant with optional subject payload filter.
        """
        qdrant_filter = None
        if subject_filter and subject_filter.lower() != "all":
            qdrant_filter = Filter(
                must=[
                    FieldCondition(
                        key="subject",
                        match=MatchValue(value=subject_filter),
                    )
                ]
            )

        try:
            results = self.qdrant.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=qdrant_filter,
                limit=top_k,
                score_threshold=min_score,
                with_payload=True,
            )
            hits = results.points
        except Exception:
            # If collection is empty or not yet created
            hits = []

        retrieved = []
        for hit in hits:
            payload = hit.payload or {}
            retrieved.append({
                "id": hit.id,
                "text": payload.get("text", ""),
                "source": payload.get("source", "unknown"),
                "subject": payload.get("subject", "General"),
                "chunk_index": payload.get("chunk_index", -1),
                "dense_score": float(hit.score),
            })
        return retrieved

    def _compute_sparse_tfidf_scores(
        self, query: str, chunks: list[dict[str, Any]]
    ) -> list[float]:
        """
        Compute TF-IDF cosine similarity between query and candidate chunk texts.
        """
        if not chunks:
            return []

        corpus = [c["text"] for c in chunks]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        try:
            tfidf_matrix = vectorizer.fit_transform(corpus)
            query_vec = vectorizer.transform([query])
            sims = cosine_similarity(query_vec, tfidf_matrix)[0]
            return [float(s) for s in sims]
        except Exception:
            # Fallback if vocabulary is too small or all stop words
            return [0.0] * len(chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.25,
        model_type: Literal["svm", "nb", "naive_bayes"] = "svm",
        subject_override: str | None = None,
        use_hybrid: bool = True,
        verbose: bool = False,
    ) -> dict[str, Any]:
        """
        Execute full scoped hybrid retrieval pipeline:
        1. Predict query subject
        2. Filter Qdrant search to predicted subject
        3. Fallback to global search if scoped search yields insufficient hits
        4. Apply TF-IDF sparse lexical re-ranking
        5. Return fused ranked results with complete pipeline execution telemetry
        """
        # Step 1: Subject Classification
        classification = self.classify_query(query, model_type=model_type)
        predicted_subject = subject_override or classification["subject"]
        confidence = classification["confidence"]

        if verbose:
            print(f"[classify] Model: {classification['model']} → Subject: '{predicted_subject}' (Confidence: {confidence:.2%})")

        # Step 2: Dense Scoped Vector Search
        query_vector = self.embed_model.encode(query, convert_to_numpy=True).tolist()
        
        # Decide whether to scope by subject
        is_scoped = False
        target_subject = None
        if subject_override:
            target_subject = subject_override
            is_scoped = True
        elif confidence >= self.confidence_threshold:
            target_subject = predicted_subject
            is_scoped = True

        candidates = []
        if is_scoped and target_subject:
            if verbose:
                print(f"[retrieve] Scoping Qdrant vector search to subject: '{target_subject}'")
            candidates = self._dense_vector_search(
                query_vector=query_vector,
                subject_filter=target_subject,
                top_k=top_k * 2,  # retrieve candidate pool for hybrid reranking
                min_score=min_score,
            )

        # Fallback to unscoped search if scoped returned no chunks or confidence was low
        fallback_triggered = False
        if not candidates:
            if is_scoped and verbose:
                print(f"[retrieve] No chunks found in scope '{target_subject}'. Expanding to global search...")
                fallback_triggered = True
            candidates = self._dense_vector_search(
                query_vector=query_vector,
                subject_filter=None,
                top_k=top_k * 2,
                min_score=min_score,
            )

        if not candidates:
            return {
                "chunks": [],
                "classification": classification,
                "scoped_subject": target_subject if is_scoped else None,
                "fallback_triggered": fallback_triggered,
                "pipeline": "Subject-Scoped Hybrid RAG",
            }

        # Step 3: Sparse Lexical Scoring (TF-IDF) & Hybrid Fusion
        if use_hybrid and len(candidates) > 1:
            sparse_scores = self._compute_sparse_tfidf_scores(query, candidates)
            for i, chunk in enumerate(candidates):
                dense_score = chunk["dense_score"]
                sparse_score = sparse_scores[i]
                # Normalized linear fusion
                fused_score = (self.hybrid_alpha * dense_score) + ((1.0 - self.hybrid_alpha) * sparse_score)
                chunk["sparse_score"] = round(sparse_score, 4)
                chunk["fused_score"] = round(fused_score, 4)
                chunk["score"] = round(fused_score, 4)
            
            # Sort by fused score descending
            candidates.sort(key=lambda x: x["fused_score"], reverse=True)
        else:
            for chunk in candidates:
                chunk["sparse_score"] = 0.0
                chunk["fused_score"] = round(chunk["dense_score"], 4)
                chunk["score"] = round(chunk["dense_score"], 4)
            candidates.sort(key=lambda x: x["dense_score"], reverse=True)

        final_chunks = candidates[:top_k]

        return {
            "chunks": final_chunks,
            "classification": classification,
            "scoped_subject": target_subject if is_scoped else None,
            "fallback_triggered": fallback_triggered,
            "pipeline": "Subject-Scoped Hybrid RAG",
        }
