#!/usr/bin/env python3
"""Free deterministic local style-preference metrics (CLI + importable helper)."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

STOCK_CLICHES = [
    "in today's fast-paced world",
    "in today's landscape",
    "here's the thing",
    "let's dive in",
    "it's worth noting",
    "the truth is",
    "game-changer",
    "tapestry",
    "testament",
    "delve",
    "supercharge",
    "at the end of the day",
]

NEGATION_RE = re.compile(r"\b(?:it'?s|this is|that'?s)\s+not\s+(?:just\s+)?[^.?!]{2,60},\s*(?:it'?s|but)\b", re.I)


def score_draft(text: str) -> dict:
    low = text.lower()
    em_dashes = text.count("—") + text.count("--")
    negations = len(NEGATION_RE.findall(text))
    cliches = sum(low.count(p) for p in STOCK_CLICHES)
    sents = [len(s.split()) for s in re.split(r"[.!?]+", text) if s.strip()]
    mean_s = sum(sents) / max(len(sents), 1)
    std_s = math.sqrt(sum((x - mean_s) ** 2 for x in sents) / max(len(sents), 1))
    score = em_dashes * 2.5 + negations * 2.0 + cliches * 3.0 + (2.0 if std_s < 4.5 else 0.0)
    return {
        "words": len(text.split()),
        "em_dashes": em_dashes,
        "negations": negations,
        "cliches": cliches,
        "sent_std": round(std_s, 1),
        "style_penalty": round(score, 2),
        "hard_clean": em_dashes == 0 and negations == 0 and cliches == 0,
    }


def _norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def compute_training_overlap(draft: str, train_texts: list[str], ngram_n: int = 8) -> dict:
    """Check whether a generated draft copies long verbatim phrases or sentences from training texts."""
    train_ngrams: set[tuple[str, ...]] = set()
    train_sents: set[str] = set()
    for t in train_texts:
        ws = _norm_words(t)
        for i in range(max(0, len(ws) - ngram_n + 1)):
            train_ngrams.add(tuple(ws[i : i + ngram_n]))
        for s in re.split(r"[.!?]+", t):
            ns = " ".join(_norm_words(s))
            if len(ns.split()) >= 7:
                train_sents.add(ns)

    d_words = _norm_words(draft)
    hits = 0
    max_run = 0
    cur_run = 0
    for i in range(max(0, len(d_words) - ngram_n + 1)):
        if tuple(d_words[i : i + ngram_n]) in train_ngrams:
            hits += 1
            cur_run = (cur_run + 1) if cur_run else ngram_n
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0

    copied_sents = []
    for s in re.split(r"[.!?]+", draft):
        ns = " ".join(_norm_words(s))
        if len(ns.split()) >= 7 and ns in train_sents:
            copied_sents.append(s.strip())

    return {
        "ngram_n": ngram_n,
        "copied_ngram_hits": hits,
        "max_copied_words": max_run,
        "copied_sentences": len(copied_sents),
        "flagged_copy": max_run >= 12 or len(copied_sents) > 0,
    }


def score_model_suite(drafts: list[str]) -> dict:
    rows = [score_draft(d) for d in drafts if d.strip()]
    n = max(len(rows), 1)
    return {
        "n": len(rows),
        "style_penalty": round(sum(r["style_penalty"] for r in rows) / n, 2),
        "hard_clean_pct": round(100.0 * sum(1 for r in rows if r["hard_clean"]) / n, 1),
        "em_dash_drafts": sum(1 for r in rows if r["em_dashes"] > 0),
        "negation_drafts": sum(1 for r in rows if r["negations"] > 0),
        "cliche_total": sum(r["cliches"] for r in rows),
        "mean_sent_std": round(sum(r["sent_std"] for r in rows) / n, 1),
    }


def score_overlap_suite(drafts: list[str], train_texts: list[str], ngram_n: int = 8) -> dict:
    rows = [compute_training_overlap(d, train_texts, ngram_n=ngram_n) for d in drafts if d.strip()]
    return {
        "n": len(rows),
        "flagged_copy_drafts": sum(1 for r in rows if r["flagged_copy"]),
        "max_copied_words": max((r["max_copied_words"] for r in rows), default=0),
        "copied_sentences_total": sum(r["copied_sentences"] for r in rows),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Score a text file with deterministic style metrics.")
    ap.add_argument("file", help="Path to text or markdown file")
    args = ap.parse_args()
    print(json.dumps(score_draft(Path(args.file).read_text(encoding="utf-8")), indent=2))
