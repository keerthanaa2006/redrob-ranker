"""
Rule-based scoring components.

Each function returns a (score, facts) pair where `facts` is a small dict of
human-readable evidence -- these facts feed directly into reasoning.py so
that every sentence in the final CSV's `reasoning` column is traceable to an
actual field in the candidate's profile. Nothing here is hallucinated: if a
fact isn't in the candidate JSON, it can't appear in the reasoning.
"""

from __future__ import annotations
from datetime import date
import math

from . import jd as JDMOD


def _full_text(candidate: dict) -> str:
    """Concatenate all free-text fields for keyword / substring checks."""
    parts = []
    profile = candidate.get("profile", {}) or {}
    parts.append(profile.get("headline", ""))
    parts.append(profile.get("summary", ""))
    for c in candidate.get("career_history", []) or []:
        parts.append(c.get("title", ""))
        parts.append(c.get("description", ""))
    for s in candidate.get("skills", []) or []:
        parts.append(s.get("name", ""))
    for cert in candidate.get("certifications", []) or []:
        parts.append(cert.get("name", ""))
    return " ".join(p for p in parts if p).lower()


def semantic_composite_text(candidate: dict) -> str:
    """Text used for the TF-IDF semantic-similarity layer -- weighted toward
    the parts of a profile a recruiter would actually read first."""
    profile = candidate.get("profile", {}) or {}
    bits = [
        profile.get("headline", "") + " ",
        profile.get("headline", "") + " ",  # headline counted twice (high signal, short)
        profile.get("summary", "") + " ",
        profile.get("current_title", "") + " " + profile.get("current_title", "") + " ",
    ]
    for c in (candidate.get("career_history", []) or [])[:4]:
        bits.append((c.get("title", "") + " ") * 2)
        bits.append(c.get("description", "") + " ")
    for s in candidate.get("skills", []) or []:
        bits.append((s.get("name", "") + " ") * 2)
    return " ".join(bits)


def title_relevance(candidate: dict) -> tuple[float, dict]:
    title = (candidate.get("profile", {}) or {}).get("current_title", "") or ""
    t = title.lower()

    for kw in JDMOD.IRRELEVANT_TITLE_KEYWORDS:
        if kw in t:
            return 0.03, {"title": title, "title_verdict": "off-track for an ML/AI IC role"}

    for kw in ["ml engineer", "machine learning engineer", "ai engineer", "ai research",
               "applied scientist", "applied ml", "nlp engineer", "research scientist",
               "search engineer", "search relevance", "retrieval engineer", "ranking engineer"]:
        if kw in t:
            return 1.0, {"title": title, "title_verdict": "directly on-target"}

    for kw in ["data scientist", "ai specialist", "software engineer (ml)"]:
        if kw in t:
            return 0.85, {"title": title, "title_verdict": "closely adjacent"}

    for kw in JDMOD.RELEVANT_TITLE_KEYWORDS:
        if kw in t:
            return 0.55, {"title": title, "title_verdict": "generalist engineering background"}

    return 0.25, {"title": title, "title_verdict": "unclear fit from title alone"}


def skill_match(candidate: dict) -> tuple[float, dict]:
    """Weighted must-have / nice-to-have coverage, with a 'trust' discount:
    a skill listed with 0 endorsements and 0 duration_months counts far less
    than one backed by endorsements and months of real use. This directly
    targets the keyword-stuffer trap (long skills list, no depth)."""
    skills = candidate.get("skills", []) or []
    text = _full_text(candidate)

    def trust(skill_entry) -> float:
        dur = skill_entry.get("duration_months") or 0
        end = skill_entry.get("endorsements") or 0
        prof = {"beginner": 0.4, "intermediate": 0.7, "advanced": 0.9, "expert": 1.0}.get(
            skill_entry.get("proficiency"), 0.5
        )
        depth = min(1.0, dur / 18.0)  # 18+ months = full credit
        endorse = min(1.0, end / 10.0)
        return prof * (0.5 + 0.35 * depth + 0.15 * endorse)

    skill_index = {(s.get("name") or "").lower(): trust(s) for s in skills}

    def coverage(bucket: dict) -> tuple[float, list[str]]:
        hit_scores, hit_names = [], []
        for canonical, aliases in bucket.items():
            best = 0.0
            for name, tval in skill_index.items():
                if any(alias in name for alias in aliases):
                    best = max(best, tval)
            if best == 0.0:
                # fall back to free-text mention (weaker signal, capped)
                if any(alias in text for alias in aliases):
                    best = 0.35
            if best > 0:
                hit_scores.append(best)
                hit_names.append(canonical)
        cov = sum(hit_scores) / len(bucket) if bucket else 0.0
        return min(1.0, cov), hit_names

    must_cov, must_hits = coverage(JDMOD.MUST_HAVE_SKILLS)
    nice_cov, nice_hits = coverage(JDMOD.NICE_TO_HAVE_SKILLS)

    score = 0.8 * must_cov + 0.2 * nice_cov
    facts = {
        "must_have_matched": must_hits,
        "nice_to_have_matched": nice_hits,
        "must_have_coverage": round(must_cov, 2),
    }
    return score, facts


def experience_fit(candidate: dict) -> tuple[float, dict]:
    yoe = (candidate.get("profile", {}) or {}).get("years_of_experience")
    if yoe is None:
        return 0.5, {"years_of_experience": None}
    lo_sweet, hi_sweet = JDMOD.EXPERIENCE_SWEET_SPOT
    lo_ok, hi_ok = JDMOD.EXPERIENCE_ACCEPTABLE
    if lo_sweet <= yoe <= hi_sweet:
        score = 1.0
    elif lo_ok <= yoe <= hi_ok:
        score = 0.85
    else:
        dist = min(abs(yoe - lo_ok), abs(yoe - hi_ok))
        score = max(0.15, 0.85 - 0.12 * dist)
    return score, {"years_of_experience": yoe}


def production_evidence(candidate: dict) -> tuple[float, dict]:
    text = _full_text(candidate)
    hits = [kw for kw in JDMOD.PRODUCTION_EVIDENCE_KEYWORDS if kw in text]
    score = min(1.0, 0.2 * len(hits))
    return score, {"production_evidence_hits": hits[:4]}


def education_score(candidate: dict) -> tuple[float, dict]:
    edu = candidate.get("education", []) or []
    if not edu:
        return 0.5, {"education": None}
    tiers = {"tier_1": 1.0, "tier_2": 0.85, "tier_3": 0.65, "tier_4": 0.5, "unknown": 0.5}
    best = max((tiers.get(e.get("tier", "unknown"), 0.5) for e in edu), default=0.5)
    top = max(edu, key=lambda e: e.get("end_year") or 0)
    return best, {"institution": top.get("institution"), "degree": top.get("degree")}


def location_fit(candidate: dict) -> tuple[float, dict]:
    profile = candidate.get("profile", {}) or {}
    loc = (profile.get("location") or "").lower()
    country = (profile.get("country") or "").lower()
    relocate = (candidate.get("redrob_signals", {}) or {}).get("willing_to_relocate", False)

    if country != "india":
        score = 0.35 if relocate else 0.12
        return score, {"location": profile.get("location"), "country": profile.get("country"),
                        "location_verdict": "outside India -- Redrob does not sponsor work visas"}

    if any(city in loc for city in JDMOD.PREFERRED_LOCATIONS):
        return 1.0, {"location": profile.get("location"), "location_verdict": "in a preferred hub (Pune/Noida)"}
    if any(city in loc for city in JDMOD.WELCOME_LOCATIONS):
        return 0.85, {"location": profile.get("location"), "location_verdict": "in a welcome city"}
    if relocate:
        return 0.65, {"location": profile.get("location"), "location_verdict": "elsewhere in India, open to relocation"}
    return 0.4, {"location": profile.get("location"), "location_verdict": "elsewhere in India, not flagged as open to relocation"}


def notice_period_score(candidate: dict) -> tuple[float, dict]:
    days = (candidate.get("redrob_signals", {}) or {}).get("notice_period_days")
    if days is None:
        return 0.7, {"notice_period_days": None}
    if days <= 30:
        return 1.0, {"notice_period_days": days}
    if days <= 60:
        return 0.75, {"notice_period_days": days}
    if days <= 90:
        return 0.55, {"notice_period_days": days}
    return 0.35, {"notice_period_days": days}


# ---------------------------------------------------------------------------
# Disqualifier checks -- these return a MULTIPLIER (<=1.0) and, if triggered,
# a short human-readable reason to surface as a "concern" in the reasoning.
# ---------------------------------------------------------------------------

def disqualifier_pure_research(candidate: dict) -> tuple[float, str | None]:
    text = _full_text(candidate)
    has_research = any(kw in text for kw in JDMOD.PURE_RESEARCH_KEYWORDS)
    has_production = any(kw in text for kw in JDMOD.PRODUCTION_EVIDENCE_KEYWORDS)
    if has_research and not has_production:
        return 0.15, "career appears purely research/academic with no evidence of production deployment"
    return 1.0, None


def disqualifier_framework_only(candidate: dict) -> tuple[float, str | None]:
    """Recent (<12mo relevant tenure) LangChain/OpenAI-wrapper-only AI exposure,
    without pre-existing production ML/retrieval experience."""
    career = candidate.get("career_history", []) or []
    text = _full_text(candidate)
    if not any(kw in text for kw in JDMOD.FRAMEWORK_ONLY_KEYWORDS):
        return 1.0, None
    # does the candidate have deeper, older ML/retrieval evidence too?
    deep_signal = any(
        any(alias in text for aliases in JDMOD.MUST_HAVE_SKILLS.values() for alias in aliases)
        for _ in [0]
    )
    ai_months = sum(
        (c.get("duration_months") or 0) for c in career
        if any(kw in (c.get("description", "") or "").lower() for kw in ["ai", "ml", "llm", "langchain"])
    )
    if ai_months < 12 and not deep_signal:
        return 0.3, "AI exposure looks recent and framework-only (LangChain/OpenAI-wrapper level)"
    return 1.0, None


def disqualifier_tech_lead_no_code(candidate: dict) -> tuple[float, str | None]:
    profile = candidate.get("profile", {}) or {}
    title = (profile.get("current_title") or "").lower()
    if not any(kw in title for kw in ["architect", "head of", "director", "vp ", "vice president"]):
        return 1.0, None
    text = _full_text(candidate)
    hands_on = any(kw in text for kw in ["implemented", "built", "wrote", "shipped", "coded", "designed and built"])
    if not hands_on:
        return 0.3, "current title suggests architecture/management scope with limited hands-on coding evidence"
    return 0.85, None


def disqualifier_title_hopper(candidate: dict) -> tuple[float, str | None]:
    career = candidate.get("career_history", []) or []
    if len(career) < 3:
        return 1.0, None
    durations = [c.get("duration_months") or 0 for c in career]
    avg = sum(durations) / len(durations)
    if avg < 18:
        return 0.4, f"average tenure per role is ~{avg:.0f} months across {len(career)} roles (title-chasing pattern)"
    return 1.0, None


def disqualifier_consulting_only(candidate: dict) -> tuple[float, str | None]:
    career = candidate.get("career_history", []) or []
    if not career:
        return 1.0, None
    companies = [(c.get("company") or "").lower() for c in career]
    is_consulting = [any(cf in comp for cf in JDMOD.CONSULTING_FIRMS) for comp in companies]
    if all(is_consulting):
        return 0.1, "entire career has been at IT-services/consulting firms with no product-company experience"
    return 1.0, None


def disqualifier_cv_speech_no_nlp(candidate: dict) -> tuple[float, str | None]:
    text = _full_text(candidate)
    has_cv_speech = any(kw in text for kw in JDMOD.CV_SPEECH_ROBOTICS_KEYWORDS)
    has_nlp = any(kw in text for kw in JDMOD.NLP_IR_KEYWORDS)
    if has_cv_speech and not has_nlp:
        return 0.25, "background is primarily computer vision/speech/robotics with no NLP/IR exposure"
    return 1.0, None


DISQUALIFIERS = [
    disqualifier_pure_research,
    disqualifier_framework_only,
    disqualifier_tech_lead_no_code,
    disqualifier_title_hopper,
    disqualifier_consulting_only,
    disqualifier_cv_speech_no_nlp,
]
