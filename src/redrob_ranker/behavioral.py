"""
Behavioral / platform-activity multiplier.

The JD and the signals doc are explicit: a perfect-on-paper candidate who
hasn't logged in for 6 months and has a 5% recruiter response rate is, for
hiring purposes, not actually available. This module turns the 23
redrob_signals into a single multiplier (roughly 0.55x - 1.15x) applied on
top of the fit score -- it can meaningfully demote an inactive "paper-perfect"
candidate below an active, slightly-less-perfect one, without letting
activity alone override a fundamental skills/role mismatch (it's a
multiplier on fit, not an additive score).
"""

from __future__ import annotations
from datetime import date, datetime


def _parse_date(s):
    if not s:
        return None
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def behavioral_multiplier(candidate: dict, today: date | None = None) -> tuple[float, dict]:
    sig = candidate.get("redrob_signals", {}) or {}
    today = today or date.today()
    mult = 1.0
    facts = {}

    # Recency of activity -- the single strongest availability signal.
    last_active = _parse_date(sig.get("last_active_date"))
    if last_active:
        days_inactive = (today - last_active).days
        facts["days_since_active"] = days_inactive
        if days_inactive <= 14:
            mult *= 1.12
        elif days_inactive <= 45:
            mult *= 1.05
        elif days_inactive <= 90:
            mult *= 0.95
        elif days_inactive <= 180:
            mult *= 0.75
        else:
            mult *= 0.55

    if sig.get("open_to_work_flag") is True:
        mult *= 1.06
    elif sig.get("open_to_work_flag") is False:
        mult *= 0.92

    rr = sig.get("recruiter_response_rate")
    if rr is not None:
        facts["recruiter_response_rate"] = rr
        mult *= 0.85 + 0.30 * rr  # 0.85x at rr=0 .. 1.15x at rr=1

    icr = sig.get("interview_completion_rate")
    if icr is not None:
        mult *= 0.90 + 0.15 * icr

    oar = sig.get("offer_acceptance_rate")
    if oar is not None and oar >= 0:  # -1 sentinel means "no prior offers" -> neutral
        mult *= 0.92 + 0.13 * oar

    pcs = sig.get("profile_completeness_score")
    if pcs is not None:
        mult *= 0.95 + 0.001 * pcs  # up to +5% for a fully complete profile

    if sig.get("verified_email"):
        mult *= 1.01
    if sig.get("verified_phone"):
        mult *= 1.01

    mult = max(0.5, min(1.2, mult))
    facts["behavioral_multiplier"] = round(mult, 3)
    return mult, facts
