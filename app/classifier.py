"""
NoteMind AI — Subject Classification Layer (Naive Bayes vs SVM)

Pipeline Role:
Sits between ingestion/retrieval and generation to label text chunks or queries
with a subject category (e.g. Operating Systems, DBMS, Computer Networks, DSA, Compiler Design).

Models Supported:
1. Multinomial Naive Bayes (Fast baseline, word frequency / bag-of-words assumption)
2. Support Vector Machine (Production classifier, maximum-margin decision boundary)
"""

from __future__ import annotations
import os
import json
import time
import sys
from pathlib import Path
from typing import Literal, Any

if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from app.dataset import get_dataset
except ImportError:
    from dataset import get_dataset

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
)

DEFAULT_MODEL_DIR = Path(__file__).parent / "models"


class SubjectClassifier:
    """
    Dual-engine subject classifier (Naive Bayes + Linear SVM with Calibrated Probabilities).
    """

    def __init__(self, model_dir: Path | str = DEFAULT_MODEL_DIR):
        self.model_dir = Path(model_dir)
        self.vectorizer: TfidfVectorizer | None = None
        self.nb_model: MultinomialNB | None = None
        self.svm_model: CalibratedClassifierCV | None = None
        self.classes_: list[str] = []
        self.metrics_: dict[str, Any] = {}

    def is_trained(self) -> bool:
        return (
            self.vectorizer is not None
            and self.nb_model is not None
            and self.svm_model is not None
            and len(self.classes_) > 0
        )

    def fit(self, texts: list[str], labels: list[str]) -> dict[str, Any]:
        """
        Fit TF-IDF vectorizer, Multinomial Naive Bayes, and Calibrated Linear SVM.
        Evaluate both models with Stratified 5-Fold Cross-Validation.
        """
        print(f"[classifier] Training on {len(texts)} samples across {len(set(labels))} classes...")

        # 1. Fit TF-IDF Vectorizer
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True,
            strip_accents="unicode",
            lowercase=True,
            stop_words="english",
        )
        X = self.vectorizer.fit_transform(texts)
        y = np.array(labels)
        self.classes_ = sorted(list(set(labels)))

        # 2. Setup Models
        # Naive Bayes Baseline
        nb = MultinomialNB(alpha=0.1)

        # Production SVM (LinearSVC calibrated with Platt scaling for well-calibrated probabilities)
        base_svm = LinearSVC(C=1.0, random_state=42)
        svm = CalibratedClassifierCV(estimator=base_svm, cv=3)

        # 3. 5-Fold Stratified Cross-Validation Evaluation
        cv = StratifiedKFold(n_splits=min(5, min(labels.count(c) for c in self.classes_)), shuffle=True, random_state=42)
        scoring = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]

        nb_cv = cross_validate(nb, X, y, cv=cv, scoring=scoring)
        svm_cv = cross_validate(svm, X, y, cv=cv, scoring=scoring)

        # 4. Train final models on entire dataset
        nb.fit(X, y)
        svm.fit(X, y)

        self.nb_model = nb
        self.svm_model = svm

        # 5. Measure inference latency
        t0 = time.perf_counter()
        for _ in range(100):
            self.nb_model.predict_proba(X[:1])
        nb_lat_ms = (time.perf_counter() - t0) * 10

        t0 = time.perf_counter()
        for _ in range(100):
            self.svm_model.predict_proba(X[:1])
        svm_lat_ms = (time.perf_counter() - t0) * 10

        self.metrics_ = {
            "num_samples": len(texts),
            "classes": self.classes_,
            "naive_bayes": {
                "accuracy": float(np.mean(nb_cv["test_accuracy"])),
                "f1_macro": float(np.mean(nb_cv["test_f1_macro"])),
                "precision_macro": float(np.mean(nb_cv["test_precision_macro"])),
                "recall_macro": float(np.mean(nb_cv["test_recall_macro"])),
                "latency_ms": round(nb_lat_ms, 3),
            },
            "svm": {
                "accuracy": float(np.mean(svm_cv["test_accuracy"])),
                "f1_macro": float(np.mean(svm_cv["test_f1_macro"])),
                "precision_macro": float(np.mean(svm_cv["test_precision_macro"])),
                "recall_macro": float(np.mean(svm_cv["test_recall_macro"])),
                "latency_ms": round(svm_lat_ms, 3),
            },
        }

        print(f"[classifier] Training complete.")
        print(f"  Naive Bayes Accuracy: {self.metrics_['naive_bayes']['accuracy']:.2%} (F1: {self.metrics_['naive_bayes']['f1_macro']:.3f})")
        print(f"  SVM Accuracy:         {self.metrics_['svm']['accuracy']:.2%} (F1: {self.metrics_['svm']['f1_macro']:.3f})")

        return self.metrics_

    def predict(
        self,
        text: str,
        model_type: Literal["svm", "nb", "naive_bayes"] = "svm",
    ) -> dict[str, Any]:
        """
        Predict the subject for a given text snippet or query.
        Returns:
            {
                "subject": str,
                "confidence": float,
                "model": str,
                "probabilities": dict[str, float]
            }
        """
        if not self.is_trained():
            raise RuntimeError("Classifier is not trained or loaded.")

        if not text or not text.strip():
            return {
                "subject": "General",
                "confidence": 0.0,
                "model": model_type,
                "probabilities": {c: 0.0 for c in self.classes_},
            }

        vec = self.vectorizer.transform([text])
        use_svm = model_type.lower() in ("svm", "linearsvc")
        model = self.svm_model if use_svm else self.nb_model
        model_name = "SVM" if use_svm else "Naive Bayes"

        probs = model.predict_proba(vec)[0]
        best_idx = int(np.argmax(probs))
        predicted_class = self.classes_[best_idx]
        confidence = float(probs[best_idx])

        prob_dict = {
            cls_name: round(float(probs[i]), 4)
            for i, cls_name in enumerate(self.classes_)
        }

        return {
            "subject": predicted_class,
            "confidence": round(confidence, 4),
            "model": model_name,
            "probabilities": prob_dict,
        }

    def predict_batch(
        self,
        texts: list[str],
        model_type: Literal["svm", "nb", "naive_bayes"] = "svm",
    ) -> list[dict[str, Any]]:
        """
        Batch predict subjects for multiple chunks efficiently.
        """
        if not self.is_trained():
            raise RuntimeError("Classifier is not trained or loaded.")

        if not texts:
            return []

        vec = self.vectorizer.transform(texts)
        use_svm = model_type.lower() in ("svm", "linearsvc")
        model = self.svm_model if use_svm else self.nb_model
        model_name = "SVM" if use_svm else "Naive Bayes"

        all_probs = model.predict_proba(vec)
        results = []
        for probs in all_probs:
            best_idx = int(np.argmax(probs))
            predicted_class = self.classes_[best_idx]
            confidence = float(probs[best_idx])
            prob_dict = {
                cls_name: round(float(probs[i]), 4)
                for i, cls_name in enumerate(self.classes_)
            }
            results.append({
                "subject": predicted_class,
                "confidence": round(confidence, 4),
                "model": model_name,
                "probabilities": prob_dict,
            })
        return results

    def save(self, dir_path: Path | str | None = None) -> None:
        """Save vectorizer, models, and metadata to disk."""
        target_dir = Path(dir_path) if dir_path else self.model_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        if not self.is_trained():
            raise RuntimeError("Cannot save untrained classifier.")

        joblib.dump(self.vectorizer, target_dir / "tfidf_vectorizer.joblib")
        joblib.dump(self.nb_model, target_dir / "nb_classifier.joblib")
        joblib.dump(self.svm_model, target_dir / "svm_classifier.joblib")

        meta = {
            "classes": self.classes_,
            "metrics": self.metrics_,
        }
        with open(target_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        print(f"[classifier] Saved models to {target_dir}")

    def load(self, dir_path: Path | str | None = None) -> bool:
        """Load vectorizer, models, and metadata from disk."""
        target_dir = Path(dir_path) if dir_path else self.model_dir
        vec_path = target_dir / "tfidf_vectorizer.joblib"
        nb_path = target_dir / "nb_classifier.joblib"
        svm_path = target_dir / "svm_classifier.joblib"
        meta_path = target_dir / "metadata.json"

        if not (vec_path.exists() and nb_path.exists() and svm_path.exists()):
            return False

        self.vectorizer = joblib.load(vec_path)
        self.nb_model = joblib.load(nb_path)
        self.svm_model = joblib.load(svm_path)

        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
                self.classes_ = meta.get("classes", [])
                self.metrics_ = meta.get("metrics", {})
        else:
            self.classes_ = list(self.nb_model.classes_)

        return True

    @classmethod
    def load_or_train(cls, model_dir: Path | str = DEFAULT_MODEL_DIR) -> SubjectClassifier:
        """
        Load existing models from disk or train on the default academic CS dataset.
        """
        classifier = cls(model_dir=model_dir)
        if classifier.load():
            return classifier

        print("[classifier] Saved models not found. Bootstrapping and training...")
        dataset = get_dataset()
        texts = [item[0] for item in dataset]
        labels = [item[1] for item in dataset]
        classifier.fit(texts, labels)
        classifier.save()
        return classifier
