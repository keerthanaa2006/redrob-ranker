"""
Streamlit sandbox for the Redrob ranker.

Run locally:
    streamlit run sandbox/app.py

Deploy on Streamlit Community Cloud (free tier) or HuggingFace Spaces
(Streamlit SDK) by pointing at this file as the app entrypoint, with
requirements.txt at the repo root. No secrets, no network calls, no GPU --
this satisfies the hackathon's sandbox requirement (Section 10.5).

The app accepts a small candidate sample (<=100 candidates) as a .jsonl or
.json upload, runs the exact same ranking pipeline used for the full
100K-candidate submission, and lets you download the resulting ranked CSV.
"""

from __future__ import annotations
import json
import sys
from pathlib import Path

import streamlit as st
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from redrob_ranker.jd import JD
from redrob_ranker.features import semantic_composite_text
from redrob_ranker.semantic import build_similarity
from redrob_ranker.scoring import score_candidate
from redrob_ranker.reasoning import build_reasoning

st.set_page_config(page_title="Redrob Candidate Ranker -- Sandbox", layout="wide")
st.title("Redrob Intelligent Candidate Ranker -- Sandbox")
st.caption(
    "Upload a small candidate sample (<=100 candidates, .jsonl or .json) to see the "
    "ranking pipeline run end-to-end. This is the same code that produces the full "
    "top-100 submission over the 100K-candidate pool -- CPU-only, no network calls, "
    "no GPU."
)

with st.expander("Job description this ranker is scoring against"):
    st.write(JD.raw_text)

uploaded = st.file_uploader("Candidate sample (.jsonl or .json)", type=["jsonl", "json"])

sample_path = Path(__file__).parent / "sample_candidates.json"
use_sample = st.checkbox("Use the bundled sample instead of uploading", value=uploaded is None)

candidates = None
if use_sample and sample_path.exists():
    candidates = json.loads(sample_path.read_text())
elif uploaded is not None:
    raw = uploaded.read().decode("utf-8")
    if uploaded.name.endswith(".jsonl"):
        candidates = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw)
        candidates = parsed if isinstance(parsed, list) else [parsed]

if candidates:
    st.write(f"Loaded **{len(candidates)}** candidates.")
    if st.button("Run ranking"):
        with st.spinner("Scoring candidates..."):
            texts = [semantic_composite_text(c) for c in candidates]
            sims = build_similarity(JD.raw_text, texts)
            results = [score_candidate(c, float(s)) for c, s in zip(candidates, sims)]

            paired = list(zip(candidates, results))
            paired.sort(key=lambda cr: (-round(cr[1]["final_score"], 4), cr[0]["candidate_id"]))

            top_n = min(len(paired), 100)
            rows = []
            for i, (cand, r) in enumerate(paired[:top_n], start=1):
                reasoning = build_reasoning(cand, i, r["facts"], r["concerns"])
                rows.append({
                    "candidate_id": cand["candidate_id"],
                    "rank": i,
                    "score": round(r["final_score"], 4),
                    "reasoning": reasoning,
                    "honeypot_flagged": r["is_honeypot"],
                })

        df = pd.DataFrame(rows)
        st.success(f"Ranked {len(df)} candidates.")
        st.dataframe(df, use_container_width=True)

        csv_df = df.drop(columns=["honeypot_flagged"])
        csv_bytes = csv_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download ranked CSV", csv_bytes, file_name="submission.csv", mime="text/csv")

        n_hp = df["honeypot_flagged"].sum()
        if n_hp:
            st.warning(f"{n_hp} candidate(s) in this sample were flagged as honeypots "
                       f"(internally inconsistent profiles) and pushed to the bottom of the ranking.")
else:
    st.info("Upload a candidate sample or check 'use the bundled sample' to get started.")
