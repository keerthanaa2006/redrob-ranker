"""
Honeypot detection.

The challenge dataset embeds ~80 candidates with subtly impossible profiles
(e.g. total months worked exceeds total years of experience by an
implausible margin, or "expert" proficiency claimed on many skills with zero
months of actual use). These are forced to relevance tier 0 in the hidden
ground truth, and a submission with >10% honeypot rate in its top 100 is
disqualified at Stage 3.

We don't have access to the hidden honeypot labels, so this module applies
the same kind of internal-consistency checks a careful recruiter (or a
careful auditor) would apply by hand: does the candidate's own data
contradict itself? We deliberately keep every check *evidence based* --
each flag is something you could point to in the raw JSON and say "look,
this is impossible" -- so the honeypot logic itself is explainable at the
Stage 5 interview, not a fitted classifier we can't defend.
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


def detect_honeypot(candidate: dict) -> tuple[bool, list[str]]:
    """Returns (is_honeypot, reasons). A candidate needs only one strong
    inconsistency to be flagged -- these checks are designed to have very
    low false-positive rates on genuine profiles."""
    reasons: list[str] = []

    profile = candidate.get("profile", {}) or {}
    career = candidate.get("career_history", []) or []
    education = candidate.get("education", []) or []
    skills = candidate.get("skills", []) or []
    yoe = profile.get("years_of_experience")

    # --- Check 1: total months worked vs. stated years of experience -------
    # Some overlap / rounding slack is normal (people round summary years,
    # dates can overlap slightly across job changes). We allow 15 months of
    # slack before calling it impossible.
    total_months = sum((c.get("duration_months") or 0) for c in career)
    if yoe is not None and total_months > 0:
        if total_months > (yoe * 12) + 15:
            reasons.append(
                f"career history totals {total_months} months worked but "
                f"profile claims only {yoe} years ({yoe*12:.0f} months) of experience"
            )

    # --- Check 2: "expert" proficiency in many skills with 0 months used ---
    zero_duration_expert = [
        s.get("name") for s in skills
        if s.get("proficiency") == "expert" and (s.get("duration_months") or 0) == 0
    ]
    if len(zero_duration_expert) >= 3:
        reasons.append(
            f"claims 'expert' proficiency in {len(zero_duration_expert)} skills "
            f"with 0 months of recorded use each: {zero_duration_expert[:5]}"
        )

    # --- Check 3: employment end_date before start_date ---------------------
    for c in career:
        sd, ed = _parse_date(c.get("start_date")), _parse_date(c.get("end_date"))
        if sd and ed and ed < sd:
            reasons.append(f"role at {c.get('company')} ends ({ed}) before it starts ({sd})")

    # --- Check 4: started working years before earliest education completed
    # (allowing 1 year slack for part-time work / internships during study)
    grad_years = [e.get("end_year") for e in education if e.get("end_year")]
    starts = [_parse_date(c.get("start_date")) for c in career]
    starts = [s for s in starts if s]
    if grad_years and starts:
        earliest_grad = min(grad_years)
        earliest_job = min(s.year for s in starts)
        if earliest_job < earliest_grad - 1:
            reasons.append(
                f"career starts in {earliest_job}, before earliest recorded "
                f"education completion in {earliest_grad}"
            )

    # --- Check 5: years_of_experience wildly exceeds age-plausible bound ---
    # If graduation year + years_of_experience implausibly overshoots "today"
    # in a way that would require working before existing, flag it. We use a
    # generous bound (graduation - 3 years, to allow for early starters).
    if grad_years and yoe:
        earliest_grad = min(grad_years)
        today_year = date.today().year
        max_plausible_yoe = today_year - (earliest_grad - 3)
        if yoe > max_plausible_yoe:
            reasons.append(
                f"claims {yoe} years of experience, which would require starting "
                f"work well before their {earliest_grad} graduation"
            )

    return (len(reasons) > 0, reasons)
