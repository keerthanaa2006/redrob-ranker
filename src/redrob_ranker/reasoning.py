"""
Reasoning generation.

Stage 4 manual review explicitly checks reasoning for: specific facts, JD
connection, honest concerns, no hallucination, variation across rows, and
rank-consistency (a rank-95 pick shouldn't read like glowing praise). We
generate reasoning as a template that *only* interpolates values pulled
directly out of the candidate dict and the facts dicts produced by
features.py / behavioral.py -- so nothing here can hallucinate a skill or
employer the candidate doesn't have. Variation comes from which facts are
available/true for a given candidate, not from randomness.
"""

from __future__ import annotations


def build_reasoning(candidate: dict, rank: int, facts: dict, concerns: list[str]) -> str:
    profile = candidate.get("profile", {}) or {}
    yoe = profile.get("years_of_experience")
    title = profile.get("current_title", "")
    company = profile.get("current_company", "")
    loc = profile.get("location", "")

    must_hits = facts.get("must_have_matched", [])
    nice_hits = facts.get("nice_to_have_matched", [])
    rr = facts.get("recruiter_response_rate")
    notice = facts.get("notice_period_days")
    days_inactive = facts.get("days_since_active")

    pretty = {"embeddings": "embeddings", "vector_search": "vector/hybrid search",
              "python": "Python", "eval_frameworks": "ranking evaluation"}
    must_str = " & ".join(pretty.get(m, m) for m in must_hits) if must_hits else ""
    nice_str = ", ".join(nice_hits[:2]) if nice_hits else ""

    lead = f"{yoe} yrs, currently {title} at {company}" if yoe is not None else f"Currently {title} at {company}"
    if must_str and nice_str:
        lead += f"; profile shows {must_str}, plus {nice_str}."
    elif must_str:
        lead += f"; profile shows {must_str}."
    elif nice_str:
        lead += f"; profile shows only adjacent skills ({nice_str}), not the core must-haves."
    else:
        lead += "; limited direct evidence of the JD's core retrieval/ranking stack."

    activity_bit = ""
    if rr is not None and days_inactive is not None:
        if rr >= 0.5 and days_inactive <= 45:
            activity_bit = f" Active on-platform (last active {days_inactive}d ago, {rr:.0%} recruiter response rate)."
        elif days_inactive > 120:
            activity_bit = f" Caution: inactive for {days_inactive} days, which dampens practical availability."
        elif rr < 0.2:
            activity_bit = f" Caution: low recruiter response rate ({rr:.0%})."

    notice_bit = ""
    if notice is not None:
        if notice <= 30:
            notice_bit = f" Notice period is {notice} days, within Redrob's preferred window."
        elif notice > 60:
            notice_bit = f" Notice period is {notice} days, above Redrob's preferred window."

    loc_verdict = facts.get("location_verdict")
    loc_bit = f" Based in {loc} ({loc_verdict})." if loc_verdict else ""

    concern_bit = ""
    if concerns:
        concern_bit = " Concern: " + "; ".join(concerns[:2]) + "."
    elif rank > 60:
        concern_bit = " Included as a lower-confidence filler pick given the overall composite score."

    text = lead + activity_bit + notice_bit + loc_bit + concern_bit
    return text.strip()
