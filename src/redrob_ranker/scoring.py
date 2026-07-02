"""
Combines the semantic layer, rule-based fit features, disqualifiers,
honeypot detection and the behavioral multiplier into one explainable
composite score per candidate.

    base_fit  = 0.28*semantic + 0.27*skills + 0.20*title
              + 0.10*production_evidence + 0.10*experience_fit + 0.05*education

    disqualifier_multiplier = product of all triggered disqualifier penalties
                               * location_fit * notice_period_fit

    final_score = base_fit * disqualifier_multiplier * behavioral_multiplier

Honeypots are forced to a near-zero score regardless of the above, so they
sink to the bottom of the ranking rather than competing for the top 100.

Every weight lives in one place (WEIGHTS below) so the whole scoring policy
is auditable and easy to defend in the Stage 5 interview.
"""

from __future__ import annotations
import numpy as np

from . import features as F
from . import behavioral as B
from . import honeypot as H

WEIGHTS = {
    "semantic": 0.28,
    "skills": 0.27,
    "title": 0.20,
    "production": 0.10,
    "experience": 0.10,
    "education": 0.05,
}


def score_candidate(candidate: dict, semantic_sim: float) -> dict:
    title_s, title_facts = F.title_relevance(candidate)
    skill_s, skill_facts = F.skill_match(candidate)
    exp_s, exp_facts = F.experience_fit(candidate)
    prod_s, prod_facts = F.production_evidence(candidate)
    edu_s, edu_facts = F.education_score(candidate)
    loc_s, loc_facts = F.location_fit(candidate)
    notice_s, notice_facts = F.notice_period_score(candidate)

    base_fit = (
        WEIGHTS["semantic"] * semantic_sim
        + WEIGHTS["skills"] * skill_s
        + WEIGHTS["title"] * title_s
        + WEIGHTS["production"] * prod_s
        + WEIGHTS["experience"] * exp_s
        + WEIGHTS["education"] * edu_s
    )

    # Hard gate: a title that's flatly off-track for an ML/AI IC role (HR
    # Manager, Civil Engineer, Sales Executive, ...) should not be rescued by
    # years-of-experience or education alone -- this is exactly the trap the
    # JD calls out ("a candidate whose title is 'Marketing Manager' is not a
    # fit, no matter how perfect their skill list looks"). Fold this in as a
    # steep multiplicative gate, not just the linear title weight, so it
    # can't be outvoted by unrelated positive features.
    if title_facts.get("title_verdict") == "off-track for an ML/AI IC role":
        base_fit *= 0.06

    disq_mult = 1.0
    concerns: list[str] = []
    for fn in F.DISQUALIFIERS:
        m, reason = fn(candidate)
        disq_mult *= m
        if reason:
            concerns.append(reason)

    # location and notice period act as softer multiplicative modifiers
    disq_mult *= (0.5 + 0.5 * loc_s)   # loc_s in [0,1] -> modifier in [0.5, 1.0]
    disq_mult *= (0.6 + 0.4 * notice_s)  # modifier in [0.6, 1.0]
    if loc_facts.get("location_verdict", "").startswith("outside India"):
        concerns.append(loc_facts["location_verdict"])
    if notice_facts.get("notice_period_days") and notice_facts["notice_period_days"] > 90:
        concerns.append(f"long notice period ({notice_facts['notice_period_days']} days)")

    behav_mult, behav_facts = B.behavioral_multiplier(candidate)

    is_honeypot, honeypot_reasons = H.detect_honeypot(candidate)

    final_score = base_fit * disq_mult * behav_mult
    if is_honeypot:
        final_score = min(final_score, 0.02) * 0.05  # force to bottom of ranking

    facts = {}
    facts.update(title_facts)
    facts.update(skill_facts)
    facts.update(exp_facts)
    facts.update(prod_facts)
    facts.update(edu_facts)
    facts.update(loc_facts)
    facts.update(notice_facts)
    facts.update(behav_facts)

    return {
        "final_score": float(final_score),
        "base_fit": float(base_fit),
        "semantic_sim": float(semantic_sim),
        "disq_mult": float(disq_mult),
        "behav_mult": float(behav_mult),
        "is_honeypot": is_honeypot,
        "honeypot_reasons": honeypot_reasons,
        "concerns": concerns,
        "facts": facts,
    }
