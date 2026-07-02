#!/usr/bin/env python3
"""
Redrob Intelligent Candidate Discovery & Ranking Challenge -- main ranker.

Usage:
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv

Runs fully offline, CPU-only, single process. On the released 100,000
candidate pool this completes in well under the 5-minute budget on a
laptop-class machine (see README.md for measured timing).

Pipeline:
  1. Stream-load all candidates (io_utils).
  2. Build a TF-IDF semantic-similarity score of every candidate against the
     JD (semantic.py) -- one fit + one matrix multiply over the whole pool.
  3. For every candidate, compute rule-based fit features, disqualifier
     multipliers, an honeypot flag, and a behavioral multiplier
     (features.py / honeypot.py / behavioral.py), then combine everything
     into one explainable composite score (scoring.py).
  4. Take the top 100 by score, break ties deterministically, generate a
     grounded reasoning sentence for each (reasoning.py), and write the CSV
     in the exact format submission_spec.md requires.
"""

from __future__ import annotations
import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from redrob_ranker.io_utils import iter_candidates
from redrob_ranker.jd import JD
from redrob_ranker.features import semantic_composite_text
from redrob_ranker.semantic import build_similarity
from redrob_ranker.scoring import score_candidate
from redrob_ranker.reasoning import build_reasoning


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True, help="Path to candidates.jsonl or .jsonl.gz")
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--top-n", type=int, default=100)
    args = ap.parse_args()

    t0 = time.time()

    print(f"[1/4] Loading candidates from {args.candidates} ...", flush=True)
    candidates = list(iter_candidates(args.candidates))
    n = len(candidates)
    print(f"      loaded {n:,} candidates in {time.time()-t0:.1f}s", flush=True)

    print("[2/4] Building TF-IDF semantic similarity against the JD ...", flush=True)
    t1 = time.time()
    texts = [semantic_composite_text(c) for c in candidates]
    sims = build_similarity(JD.raw_text, texts)
    print(f"      similarity computed in {time.time()-t1:.1f}s", flush=True)

    print("[3/4] Scoring candidates (rules + disqualifiers + honeypot + behavior) ...", flush=True)
    t2 = time.time()
    results = []
    for cand, sim in zip(candidates, sims):
        r = score_candidate(cand, float(sim))
        results.append((cand, r))
    print(f"      scored {n:,} candidates in {time.time()-t2:.1f}s", flush=True)

    print("[4/4] Selecting top {} and writing CSV ...".format(args.top_n), flush=True)
    t3 = time.time()
    # Select the top N by raw (unrounded) score first.
    results.sort(key=lambda cr: (-cr[1]["final_score"], cr[0]["candidate_id"]))
    top = results[: args.top_n]

    # Round to 4dp for display, then do the FINAL sort on the rounded score
    # with candidate_id ascending as the tie-break -- this guarantees the
    # output satisfies the spec's tie-break rule even when rounding creates
    # new ties that didn't exist in the raw scores.
    rounded = [(cand, r, round(r["final_score"], 4)) for cand, r in top]
    rounded.sort(key=lambda t: (-t[2], t[0]["candidate_id"]))
    rows = rounded

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for i, (cand, r, s) in enumerate(rows, start=1):
            reasoning = build_reasoning(cand, i, r["facts"], r["concerns"])
            writer.writerow([cand["candidate_id"], i, f"{s:.4f}", reasoning])

    honeypots_in_top = sum(1 for _, r, _ in rows if r["is_honeypot"])
    print(f"      wrote {len(rows)} rows to {out_path} in {time.time()-t3:.1f}s", flush=True)
    print(f"      honeypots detected in top {args.top_n}: {honeypots_in_top} "
          f"({100*honeypots_in_top/len(rows):.1f}%)", flush=True)
    print(f"TOTAL runtime: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
