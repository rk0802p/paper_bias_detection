#!/usr/bin/env python3
"""Reproducible evaluation script for paper_bias_detection.

Evaluates:
1. PDF text extraction + section extraction coverage on real open-access arXiv papers.
2. Plagiarism retrieval Recall@5 (whether the source paper's title appears in top-5 matches).
3. Traditional TF-IDF + LogisticRegression bias baseline on data/annotated/sample_annotations.csv.
"""

import io
import json
import logging
import os
import sys
import time
from difflib import SequenceMatcher

import pdfplumber
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

logging.disable(logging.WARNING)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "backend"))

from src.plagiarism_checker import analyze_section, extract_sections  # noqa: E402

ARXIV_BENCHMARK_PAPERS = [
    ("1706.03762", "Attention Is All You Need"),
    ("1810.04805", "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"),
    ("1512.03385", "Deep Residual Learning for Image Recognition"),
    ("1412.6980", "Adam: A Method for Stochastic Optimization"),
    ("1502.03167", "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift"),
]


def _title_match(a: str, b: str) -> bool:
    a_norm = " ".join(a.lower().split())
    b_norm = " ".join(b.lower().split())
    if not a_norm or not b_norm:
        return False
    return (
        a_norm in b_norm
        or b_norm in a_norm
        or SequenceMatcher(None, a_norm, b_norm).ratio() >= 0.75
    )


def evaluate_arxiv_pipeline():
    print("=== 1. Real arXiv PDF Extraction, Sectioning & Retrieval Eval ===")
    session = requests.Session()
    session.headers.update({"User-Agent": "ResearchPaperAnalyzerEval/1.0"})

    section_hits = {k: 0 for k in ("Title", "Abstract", "Methodology", "Conclusions")}
    recall_at_5_hits = 0
    latencies = []
    details = []

    for arxiv_id, expected_title in ARXIV_BENCHMARK_PAPERS:
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        resp = session.get(pdf_url, timeout=30)
        resp.raise_for_status()

        with pdfplumber.open(io.BytesIO(resp.content)) as pdf:
            full_text = "\n".join((page.extract_text() or "") for page in pdf.pages)

        t0 = time.perf_counter()
        sections = extract_sections(full_text)
        for key in section_hits:
            if len(sections.get(key, "").strip()) >= 30:
                section_hits[key] += 1

        abstract_res = analyze_section(sections.get("Abstract", ""), top_k=5)
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)

        matches = abstract_res.get("matches", [])
        hit = any(_title_match(expected_title, m.get("title", "")) for m in matches)
        if hit:
            recall_at_5_hits += 1

        top_pct = abstract_res.get("best_similarity_percent", 0.0)
        details.append(
            {
                "arxiv_id": arxiv_id,
                "expected_title": expected_title,
                "sections_found": [k for k in section_hits if len(sections.get(k, "").strip()) >= 30],
                "recall_at_5": hit,
                "top_similarity_percent": top_pct,
                "elapsed_s": round(elapsed, 2),
            }
        )
        print(
            f"  [{arxiv_id}] sections={len(details[-1]['sections_found'])}/4 "
            f"recall@5={hit} top_sim={top_pct:.1f}% time={elapsed:.2f}s"
        )

    n = len(ARXIV_BENCHMARK_PAPERS)
    summary = {
        "papers_evaluated": n,
        "section_extraction_coverage": {k: f"{v}/{n}" for k, v in section_hits.items()},
        "abstract_retrieval_recall_at_5": round(recall_at_5_hits / n, 4),
        "avg_abstract_check_seconds": round(sum(latencies) / n, 2),
        "details": details,
    }
    return summary


def evaluate_bias_baseline():
    print("\n=== 2. Traditional TF-IDF Bias Baseline Eval ===")
    import pandas as pd

    csv_path = os.path.join(REPO_ROOT, "data", "annotated", "sample_annotations.csv")
    if not os.path.exists(csv_path):
        print(f"  Skipping: {csv_path} not found.")
        return None

    df = pd.read_csv(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(
        df["sentence"], df["binary_label"], test_size=0.3, random_state=42, stratify=df["binary_label"]
    )
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
    X_tr = vec.fit_transform(X_train)
    X_te = vec.transform(X_test)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_tr, y_train)
    preds = clf.predict(X_te)

    acc = accuracy_score(y_test, preds)
    macro_f1 = f1_score(y_test, preds, average="macro")
    print(f"  Dataset size: {len(df)} (train={len(X_train)}, test={len(X_test)})")
    print(f"  Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f}")
    return {
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
    }


def evaluate_gemini_bias(delay_seconds: float = 4.2):
    """Evaluate BiasAnalyzer (Gemini) on sample_annotations.csv when GEMINI_API_KEY is set."""
    import csv
    from sklearn.metrics import cohen_kappa_score, precision_score, recall_score
    from src.bias_analyzer import BiasAnalyzer

    if not os.getenv("GEMINI_API_KEY"):
        print("\n=== 3. Gemini BiasAnalyzer Eval (skipped: GEMINI_API_KEY not set) ===")
        return None

    print("\n=== 3. Gemini BiasAnalyzer Eval ===")
    analyzer = BiasAnalyzer()
    csv_path = os.path.join(REPO_ROOT, "data", "annotated", "sample_annotations.csv")
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    y_true, y_pred = [], []
    type_hits, type_total, errors = 0, 0, 0
    for row in rows:
        res = analyzer.analyze_paper_sections({"Excerpt": row["sentence"]})
        if res.error:
            errors += 1
        else:
            label = int(row["binary_label"])
            expected_type = row["bias_type"].strip().lower()
            pred = 1 if len(res.biases) > 0 else 0
            if label == 1 and pred == 1:
                type_total += 1
                pred_types = [b.type.lower().replace(" ", "_") for b in res.biases]
                if any(expected_type in pt or pt in expected_type for pt in pred_types):
                    type_hits += 1
            y_true.append(label)
            y_pred.append(pred)
        time.sleep(delay_seconds)

    if not y_true:
        return {"evaluated": 0, "total": len(rows), "errors": errors}

    return {
        "evaluated": len(y_true),
        "total": len(rows),
        "errors": errors,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "cohen_kappa": round(float(cohen_kappa_score(y_true, y_pred)), 4),
        "bias_type_match": f"{type_hits}/{type_total}" if type_total else "0/0",
    }


if __name__ == "__main__":
    arxiv_summary = evaluate_arxiv_pipeline()
    bias_summary = evaluate_bias_baseline()
    gemini_summary = evaluate_gemini_bias() if "--with-gemini" in sys.argv else None
    print("\n=== Summary JSON ===")
    print(
        json.dumps(
            {
                "arxiv_eval": arxiv_summary,
                "bias_baseline_eval": bias_summary,
                "gemini_bias_eval": gemini_summary,
            },
            indent=2,
        )
    )
