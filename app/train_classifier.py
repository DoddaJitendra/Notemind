"""
NoteMind AI — Classifier Training & Evaluation CLI
Trains and compares Multinomial Naive Bayes vs Support Vector Machine (Linear SVM)
on Computer Science subject text datasets.

Usage:
    python app/train_classifier.py
    python app/train_classifier.py --data custom_data.json --out app/models
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np

if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from app.classifier import SubjectClassifier, DEFAULT_MODEL_DIR
    from app.dataset import get_dataset
except ImportError:
    from classifier import SubjectClassifier, DEFAULT_MODEL_DIR
    from dataset import get_dataset


def print_comparison_table(metrics: dict) -> None:
    """Print side-by-side performance evaluation metrics for NB vs SVM."""
    nb = metrics["naive_bayes"]
    svm = metrics["svm"]

    print("\n" + "=" * 68)
    print("           MODEL PERFORMANCE COMPARISON (5-Fold Cross-Validation)")
    print("=" * 68)
    print(f"{'Metric':<22} | {'Multinomial Naive Bayes':<20} | {'Linear SVM (Calibrated)':<20}")
    print("-" * 68)
    print(f"{'Accuracy':<22} | {nb['accuracy']:>19.2%} | {svm['accuracy']:>19.2%}")
    print(f"{'Macro Precision':<22} | {nb['precision_macro']:>19.2%} | {svm['precision_macro']:>19.2%}")
    print(f"{'Macro Recall':<22} | {nb['recall_macro']:>19.2%} | {svm['recall_macro']:>19.2%}")
    print(f"{'Macro F1-Score':<22} | {nb['f1_macro']:>19.4f} | {svm['f1_macro']:>19.4f}")
    nb_lat = f"{nb['latency_ms']:.3f} ms"
    svm_lat = f"{svm['latency_ms']:.3f} ms"
    print(f"{'Inference Latency':<22} | {nb_lat:>19} | {svm_lat:>19}")
    print("=" * 68)

    print("\n[Architecture Analysis]")
    print("• Naive Bayes (MultinomialNB):")
    print("  - Assumes word independence given the class P(w_1, w_2 | C) = P(w_1 | C) * P(w_2 | C).")
    print("  - Fastest training and inference; highly effective when subject jargon is distinct.")
    print("• Support Vector Machine (LinearSVC):")
    print("  - Maximizes hyperplane margin in high-dimensional TF-IDF space.")
    print("  - Handles overlapping vocabulary across related subjects (e.g., OS vs Architecture) more effectively.")


def show_top_features(classifier: SubjectClassifier, top_n: int = 6) -> None:
    """Print top TF-IDF features that define each subject."""
    if not classifier.is_trained():
        return

    feature_names = np.array(classifier.vectorizer.get_feature_names_out())
    classes = classifier.classes_

    print("\n" + "-" * 68)
    print(f"Top Characteristic Vocabulary per Subject (Top {top_n} N-grams)")
    print("-" * 68)

    # For Naive Bayes feature log probabilities
    for i, cls_name in enumerate(classes):
        top_indices = np.argsort(classifier.nb_model.feature_log_prob_[i])[-top_n:][::-1]
        top_words = feature_names[top_indices]
        print(f"  • {cls_name:<30} : {', '.join(top_words)}")
    print("-" * 68)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Subject Classifier for NoteMind AI")
    parser.add_argument("--data", type=Path, default=None, help="Path to JSON file with [{'text': ..., 'label': ...}]")
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL_DIR, help="Directory to save trained models")
    args = parser.parse_args()

    if args.data and args.data.exists():
        with open(args.data, "r", encoding="utf-8") as f:
            raw = json.load(f)
            texts = [item["text"] for item in raw]
            labels = [item["label"] for item in raw]
        print(f"[train] Loaded custom dataset from {args.data} ({len(texts)} samples)")
    else:
        dataset = get_dataset()
        texts = [item[0] for item in dataset]
        labels = [item[1] for item in dataset]
        print(f"[train] Using default CS subject dataset ({len(texts)} samples)")

    classifier = SubjectClassifier(model_dir=args.out)
    metrics = classifier.fit(texts, labels)
    classifier.save()

    print_comparison_table(metrics)
    show_top_features(classifier)

    # Quick test sample predictions
    test_queries = [
        "What is virtual memory paging?",
        "How do B-tree indexes speed up SQL queries in DBMS?",
        "Explain TCP 3-way handshake and packet flow",
        "What is the time complexity of QuickSort vs MergeSort?",
        "Explain syntax directed translation and parse trees in compilers",
    ]

    print("\n[Sample Query Classification Test (SVM vs NB)]")
    for q in test_queries:
        svm_res = classifier.predict(q, model_type="svm")
        nb_res = classifier.predict(q, model_type="nb")
        print(f"  Query: \"{q}\"")
        print(f"    ↳ SVM: {svm_res['subject']} (conf: {svm_res['confidence']:.2%})")
        print(f"    ↳ NB : {nb_res['subject']} (conf: {nb_res['confidence']:.2%})")


if __name__ == "__main__":
    main()
