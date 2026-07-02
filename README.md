# Redrob Intelligent Candidate Ranker

A hybrid, fully-explainable ranking system built for Redrob's **Intelligent
Candidate Discovery & Ranking Challenge**. It reads the JD once, reads all
100,000 candidate profiles, and produces a ranked top-100 shortlist with a
grounded, per-candidate justification -- entirely offline, CPU-only, in
under two minutes.

## TL;DR -- reproduce the submission

```bash
pip install -r requirements.txt

# Run with JSON
python rank.py --candidates sandbox/sample_candidates.json --out redrob_ranker_submission.csv

# (Also supports JSONL if provided)
# python rank.py --candidates candidates.jsonl --out submission.csv
python validate_submission.py submission.csv   # organizer-provided validator
```

Measured on a single-core, ~4GB-RAM container (well below the 16GB/CPU-only
budget in the spec): **~90 seconds end-to-end** for the full 100,000-candidate
pool, header-to-CSV. No pre-computation step is required -- everything in the
pipeline (including the TF-IDF fit) happens inside that single `rank.py` run.

## Why this architecture

The JD is explicit that keyword matching is the wrong answer, and the
hidden ground truth is built to punish exactly that: keyword-stuffers,
plain-language candidates who never say "RAG" but clearly built the real
thing, "behavioral twins" who differ only in platform activity, and ~80
honeypots with internally-impossible profiles. A single embedding-similarity
number can't tell any of these apart on its own -- and a pure keyword filter
actively rewards the traps. So the system is a **hybrid of three
independent, individually-defensible layers**, combined multiplicatively so
that no single layer can be gamed in isolation:

| Layer | What it catches | Module |
|---|---|---|
| **Semantic similarity** (TF-IDF + cosine, 1-2 grams) | Candidates whose free-text career descriptions substantively echo the JD's actual subject matter (retrieval, ranking, embeddings, evaluation), independent of exact keyword overlap | `semantic.py` |
| **Rule-based fit features** (title relevance, skill *trust* -- endorsements & duration, not just presence -- production evidence, experience-band fit, education) | Keyword-stuffers (skills list full of AI terms but 0 months used, 0 endorsements) and title mismatches (perfect skills, "Marketing Manager" title) | `features.py` |
| **Explicit disqualifiers** (pure-research-only, LangChain-wrapper-only AI exposure, tech-lead-not-coding, title-hopping, consulting-only career, CV/speech-without-NLP) | The specific disqualifiers the JD spells out by name in "things we explicitly do NOT want" | `features.py` |
| **Honeypot detector** (internal consistency checks: total months worked vs. stated experience, "expert" skills with 0 months of use, impossible date ordering, work-before-graduation) | The ~80 honeypot candidates with subtly impossible profiles | `honeypot.py` |
| **Behavioral multiplier** (recency of activity, recruiter response rate, interview completion, offer acceptance, open-to-work flag) | "Perfect-on-paper but hasn't logged in for 6 months" candidates, per the JD's explicit instruction to down-weight them | `behavioral.py` |

### Why TF-IDF instead of a neural embedding model

The compute constraints (CPU-only, no GPU, **no network during ranking**,
5-minute wall clock for 100K candidates) rule out calling a hosted embedding
API and make shipping + loading a multi-hundred-MB transformer checkpoint a
real risk against the time budget. TF-IDF + cosine similarity is genuinely
semantic in the sense that matters here -- it rewards vocabulary used *in
the context the JD cares about*, weighted by corpus-wide rarity, not raw
keyword counts -- while being deterministic, dependency-light
(`scikit-learn` only), and fast enough to fit and score the entire pool in
about 30 seconds on a single CPU core. It's also intentionally the
*second-heaviest* signal, not the only one: the rule-based layer does the
work of distinguishing "uses ML vocabulary because they do ML" from "uses ML
vocabulary because they pasted a skills list."

### Scoring formula

```
base_fit   = 0.28*semantic + 0.27*skills + 0.20*title
           + 0.10*production_evidence + 0.10*experience_fit + 0.05*education

# hard gate: titles that are flatly off-track (HR Manager, Civil Engineer, ...)
# can't be rescued by unrelated positive features
if title is off-track: base_fit *= 0.06

disqualifier_mult = product of triggered disqualifier penalties
                     * location_fit_modifier * notice_period_modifier

final_score = base_fit * disqualifier_mult * behavioral_multiplier

if honeypot: final_score is forced near zero (sinks out of top 100)
```

Every weight lives in `scoring.py`'s `WEIGHTS` dict -- there is no
hidden/learned parameter anywhere in the pipeline, which is deliberate:
every score is traceable back to specific fields in the candidate JSON, and
every reasoning sentence is built by interpolating those same fields
(`reasoning.py`), so nothing in the `reasoning` column can hallucinate a
skill or employer the candidate doesn't have.

### What this system deliberately does *not* do

- It does not call any hosted LLM during ranking (compute constraints
  forbid it, and it wouldn't scale to a 200K+ pool in production anyway --
  the whole point of the constraint).
- It does not special-case honeypot candidate IDs. The detector runs
  generic consistency checks; it would still work if the exact honeypot
  set changed.
- It does not use a single opaque similarity score as the whole system. A
  recruiter reading the JD forms compound judgments ("great skills but
  wrong seniority," "right skills but the title says otherwise") --  the
  scoring formula is structured the same way, on purpose.

## Repository layout

```
rank.py                        # CLI entrypoint -- produces the submission CSV
src/redrob_ranker/
  jd.py                        # Structured JD requirements (must-haves, disqualifiers, locations)
  io_utils.py                  # Streaming JSONL / JSONL.GZ loader
  features.py                  # Title / skill / experience / education / disqualifier scoring
  semantic.py                  # TF-IDF cosine similarity vs. the JD
  behavioral.py                # redrob_signals -> availability/credibility multiplier
  honeypot.py                  # Internal-consistency impossible-profile detector
  scoring.py                   # Combines all layers into one explainable composite
  reasoning.py                 # Grounded, fact-only reasoning-sentence generator
tests/test_scoring.py          # Sanity tests: stuffer-vs-practitioner, honeypot detection, etc.
sandbox/app.py                 # Streamlit sandbox app (upload a sample, rank it, download CSV)
submission_metadata.yaml       # Filled-in metadata for this submission
```

## Testing

```bash
python tests/test_scoring.py
```

Covers: a keyword-stuffed off-track title loses to a genuine practitioner;
honeypot profiles (zero-duration "expert" skills, impossible total
experience) are correctly flagged; an inactive candidate is down-weighted
relative to an otherwise-identical active twin; off-track titles are scored
below on-track titles.

## Sandbox / reproducibility demo

`sandbox/app.py` is a Streamlit app that runs this exact pipeline against a
small uploaded sample (or the bundled 50-candidate sample) and lets you
download the resulting ranked CSV, for a fast sanity check before the full
Stage 3 reproduction. Deploy it for free on Streamlit Community Cloud or
HuggingFace Spaces (Streamlit SDK):

```bash
streamlit run sandbox/app.py
```

## Honest limitations

- The disqualifier checks (pure-research-only, consulting-only, etc.) are
  keyword/pattern heuristics over free text. They will occasionally
  misfire on an unusually-worded but legitimate profile -- we've erred
  toward the false-positive rate the JD itself accepts ("we're explicitly
  OK with 10 great matches instead of 1000 maybes").
- The honeypot detector only catches the categories of internal
  inconsistency we could reason about from the schema (dates, durations,
  proficiency-vs-usage). Honeypot signals we have no data for (e.g.
  "8 years at a company founded 3 years ago" needs a company-founding-date
  field we don't have) aren't checked.
- TF-IDF has no notion of synonymy beyond n-gram overlap ("dense retrieval"
  vs. "vector search" only overlap partially) -- this is why it is weighted
  below, not above, the explicit skill-alias dictionary in `features.py`,
  which is where true synonym handling lives.
