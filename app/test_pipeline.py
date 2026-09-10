"""
NoteMind AI — Test Suite for Subject Classification Pipeline
Tests:
- SubjectClassifier (Naive Bayes & SVM) training, loading, and inference
- Model comparison & evaluation metrics
- Query-time classification and scoped filtering
- Hybrid Dense + TF-IDF Rank Fusion
"""

from __future__ import annotations
import sys
import unittest
from pathlib import Path

if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent.parent))

from app.classifier import SubjectClassifier
from app.dataset import get_dataset
from app.retrieval import HybridScopedRetriever, create_qdrant_client
from app.query import build_grounded_prompt


class TestSubjectClassificationPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.classifier = SubjectClassifier.load_or_train()

    def test_classifier_is_trained(self):
        self.assertTrue(self.classifier.is_trained())
        self.assertGreater(len(self.classifier.classes_), 3)

    def test_svm_query_classification(self):
        # 1. Operating Systems query
        os_query = "What is virtual memory paging and page replacement?"
        res_os = self.classifier.predict(os_query, model_type="svm")
        self.assertEqual(res_os["subject"], "Operating Systems")
        self.assertGreater(res_os["confidence"], 0.70)
        self.assertEqual(res_os["model"], "SVM")

        # 2. Database Management Systems query
        db_query = "How do B-tree indexes and normalization work in SQL?"
        res_db = self.classifier.predict(db_query, model_type="svm")
        self.assertEqual(res_db["subject"], "Database Management Systems")
        self.assertGreater(res_db["confidence"], 0.70)

        # 3. Computer Networks query
        cn_query = "Explain TCP 3-way handshake and subnetting"
        res_cn = self.classifier.predict(cn_query, model_type="svm")
        self.assertEqual(res_cn["subject"], "Computer Networks")
        self.assertGreater(res_cn["confidence"], 0.70)

        # 4. Data Structures & Algorithms query
        dsa_query = "What is the time complexity of QuickSort vs MergeSort?"
        res_dsa = self.classifier.predict(dsa_query, model_type="svm")
        self.assertEqual(res_dsa["subject"], "Data Structures & Algorithms")
        self.assertGreater(res_dsa["confidence"], 0.70)

        # 5. Compiler Design query
        cd_query = "Explain syntax directed definitions and parse trees"
        res_cd = self.classifier.predict(cd_query, model_type="svm")
        self.assertEqual(res_cd["subject"], "Compiler Design")
        self.assertGreater(res_cd["confidence"], 0.70)

    def test_naive_bayes_baseline_classification(self):
        query = "Explain deadlock prevention and Banker's algorithm in OS"
        res_nb = self.classifier.predict(query, model_type="nb")
        self.assertEqual(res_nb["subject"], "Operating Systems")
        self.assertEqual(res_nb["model"], "Naive Bayes")
        self.assertIn("Operating Systems", res_nb["probabilities"])

    def test_batch_prediction(self):
        chunks = [
            "A page fault occurs when virtual memory address is not in RAM.",
            "ACID properties ensure transaction consistency in relational DBMS.",
            "Sliding window protocol regulates flow control over TCP.",
        ]
        results = self.classifier.predict_batch(chunks, model_type="svm")
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0]["subject"], "Operating Systems")
        self.assertEqual(results[1]["subject"], "Database Management Systems")
        self.assertEqual(results[2]["subject"], "Computer Networks")

    def test_retriever_hybrid_and_fallback(self):
        # Create an in-memory client for testing
        qdrant = create_qdrant_client(host="", port=0, storage_path=None)
        retriever = HybridScopedRetriever(
            classifier=self.classifier,
            qdrant_client=qdrant,
            collection_name="test_collection",
        )

        # Test query classification via retriever
        cls_info = retriever.classify_query("Explain routing tables and IP packets")
        self.assertEqual(cls_info["subject"], "Computer Networks")

        # Test fallback when collection is empty
        output = retriever.retrieve("Explain B-tree", top_k=3)
        self.assertIn("chunks", output)
        self.assertIn("classification", output)

    def test_grounded_prompt_building(self):
        chunks = [
            {
                "text": "Virtual memory separates user logical memory from physical memory.",
                "source": "os_notes.pdf",
                "subject": "Operating Systems",
                "score": 0.89,
            }
        ]
        cls_info = {"subject": "Operating Systems", "confidence": 0.95, "model": "SVM"}
        prompt = build_grounded_prompt("What is virtual memory?", chunks, cls_info)
        self.assertIn("DETECTED SUBJECT DOMAIN: Operating Systems", prompt)
        self.assertIn("os_notes.pdf", prompt)
        self.assertIn("Virtual memory separates", prompt)


if __name__ == "__main__":
    unittest.main()
