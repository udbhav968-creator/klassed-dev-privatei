import argparse
import json
import sys
from pathlib import Path

from ..retrieval_backends import (
    CLEAN_QS_PATH,
    EmbeddingRetriever,
    chapter_documents,
    char_ngram_encoder,
    evaluate_retriever,
    sentence_transformer_encoder,
)
from ..train_psychometric_and_rag_models import _default_rag_heldout_rows
from .dense_difficulty import lsa_standin_encoder, run_dense_difficulty

MODEL_DIR = Path(__file__).resolve().parents[1]
REPORT_PATH = MODEL_DIR / "deep" / "dense_challengers_report.json"
DEFAULT_MODELS = ("intfloat/multilingual-e5-small", "BAAI/bge-small-en-v1.5", "BAAI/bge-m3")
PROMPTS = {
    "e5": ("passage: ", "query: "),
    "bge-small": ("", "Represent this sentence for searching relevant passages: "),
    "qwen3-embedding": ("", "Instruct: Given a NEET question, retrieve the NCERT chapter that covers it\nQuery: "),
    "embeddinggemma": ("title: none | text: ", "task: search result | query: "),
}
CANDIDATES_TO_CONSIDER = (
    "intfloat/multilingual-e5-small",
    "BAAI/bge-small-en-v1.5",
    "BAAI/bge-m3",
    "Alibaba-NLP/gte-modernbert-base",
    "Qwen/Qwen3-Embedding-0.6B",
    "google/embeddinggemma-300m",
)


def prompts_for(model_name: str) -> tuple[str, str]:
    low = model_name.lower()
    for key, value in PROMPTS.items():
        if key in low:
            return value
    return ("", "")


def run_one(model_name: str | None, limit: int | None = None) -> dict:
    clean_qs = json.loads(CLEAN_QS_PATH.read_text(encoding="utf-8"))
    docs, chapters = chapter_documents(clean_qs)
    heldout = _default_rag_heldout_rows(clean_qs)
    if limit:
        heldout = heldout[:limit]
    if model_name is None:
        encoder, label, semantic = char_ngram_encoder(docs), "char_ngram_tfidf (offline stand-in, lexical)", False
        difficulty_encoder = lsa_standin_encoder()
        doc_prefix, query_prefix = "", ""
    else:
        encoder, label, semantic = sentence_transformer_encoder(model_name), model_name, True
        difficulty_encoder = encoder
        doc_prefix, query_prefix = prompts_for(model_name)
    retriever = EmbeddingRetriever(encoder, docs, chapters, label, doc_prefix, query_prefix)
    return {
        "encoder": label,
        "semantic": semantic,
        "retrieval": evaluate_retriever(retriever, heldout),
        "difficulty": run_dense_difficulty(difficulty_encoder, label, semantic, max_rows=limit),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=list(DEFAULT_MODELS))
    parser.add_argument("--offline-standin", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    names = [None] if args.offline_standin else args.models
    results = []
    errors = []
    for name in names:
        print(f"running {name or 'offline stand-in'} ...", flush=True)
        try:
            results.append(run_one(name, args.limit))
        except Exception as exc:
            print(f"failed {name or 'offline stand-in'}: {type(exc).__name__}: {exc}", flush=True)
            errors.append({"encoder": name or "offline_standin", "error": f"{type(exc).__name__}: {exc}"})
    report = {
        "protocol": "retrieval: the production retriever's held-out questions; difficulty: v2.1's folds and labels",
        "production_reference": {"retrieval_top1": 0.3491, "retrieval_top3": 0.5344, "difficulty_accuracy": 0.8218, "difficulty_macro_f1": 0.769},
        "models_worth_trying": list(CANDIDATES_TO_CONSIDER),
        "note": "scores are only comparable for semantic encoders when limit is not set; no encoder is promoted by this report",
        "results": results,
        "errors": errors,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({r["encoder"]: {"retrieval_top1": r["retrieval"]["top1_chapter_accuracy"], "difficulty_macro_f1": r["difficulty"]["challengers"]["dense_embedding_logreg"]["all_rows"]["macro_f1"]} for r in results}, indent=2))
    return 0 if results else 1


if __name__ == "__main__":
    sys.exit(main())
