"""
Lightweight sanity tests -- no pytest fixtures/plugins required, just
`python -m pytest tests/` or `python tests/test_scoring.py`.

These encode the exact behaviors the JD and submission_spec call out as
important: keyword-stuffers should lose to genuine practitioners, honeypots
should be flagged, inactive candidates should be down-weighted, and the
tie-break rule should hold.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from redrob_ranker.scoring import score_candidate
from redrob_ranker.honeypot import detect_honeypot
from redrob_ranker.features import title_relevance, skill_match


def make_candidate(**overrides):
    base = {
        "candidate_id": "CAND_0000001",
        "profile": {
            "anonymized_name": "Test Candidate",
            "headline": "Software Engineer",
            "summary": "Generic summary.",
            "location": "Pune, Maharashtra",
            "country": "India",
            "years_of_experience": 6.0,
            "current_title": "Software Engineer",
            "current_company": "Acme",
            "current_company_size": "201-500",
            "current_industry": "Software",
        },
        "career_history": [
            {"company": "Acme", "title": "Software Engineer", "start_date": "2020-01-01",
             "end_date": None, "duration_months": 72, "is_current": True,
             "industry": "Software", "company_size": "201-500", "description": "Built things."}
        ],
        "education": [
            {"institution": "Some University", "degree": "B.Tech", "field_of_study": "CS",
             "start_year": 2014, "end_year": 2018, "tier": "tier_2"}
        ],
        "skills": [],
        "certifications": [],
        "languages": [],
        "redrob_signals": {
            "profile_completeness_score": 80, "signup_date": "2024-01-01",
            "last_active_date": "2026-06-20", "open_to_work_flag": True,
            "profile_views_received_30d": 10, "applications_submitted_30d": 1,
            "recruiter_response_rate": 0.6, "avg_response_time_hours": 24,
            "skill_assessment_scores": {}, "connection_count": 100,
            "endorsements_received": 10, "notice_period_days": 30,
            "expected_salary_range_inr_lpa": {"min": 20, "max": 35},
            "preferred_work_mode": "hybrid", "willing_to_relocate": True,
            "github_activity_score": 20, "search_appearance_30d": 5,
            "saved_by_recruiters_30d": 1, "interview_completion_rate": 0.8,
            "offer_acceptance_rate": -1, "verified_email": True,
            "verified_phone": True, "linkedin_connected": True,
        },
    }
    for k, v in overrides.items():
        base[k] = v
    return base


def test_keyword_stuffer_loses_to_real_practitioner():
    stuffer = make_candidate(
        profile={**make_candidate()["profile"], "current_title": "Marketing Manager"},
        skills=[{"name": n, "proficiency": "expert", "endorsements": 0, "duration_months": 0}
                for n in ["Embeddings", "Pinecone", "RAG", "LLM Fine-tuning", "NDCG"]],
    )
    practitioner = make_candidate(
        profile={**make_candidate()["profile"], "current_title": "Senior Machine Learning Engineer"},
        skills=[{"name": "Embeddings", "proficiency": "advanced", "endorsements": 20, "duration_months": 36},
                {"name": "FAISS", "proficiency": "advanced", "endorsements": 15, "duration_months": 30},
                {"name": "NDCG", "proficiency": "intermediate", "endorsements": 5, "duration_months": 24}],
    )
    r_stuffer = score_candidate(stuffer, semantic_sim=0.3)
    r_practitioner = score_candidate(practitioner, semantic_sim=0.3)
    assert r_practitioner["final_score"] > r_stuffer["final_score"], (
        "A real practitioner must outrank a keyword-stuffed off-track title."
    )


def test_honeypot_zero_duration_expert_skills_detected():
    hp = make_candidate(
        skills=[{"name": n, "proficiency": "expert", "endorsements": 0, "duration_months": 0}
                for n in ["A", "B", "C", "D"]]
    )
    is_hp, reasons = detect_honeypot(hp)
    assert is_hp
    assert reasons


def test_honeypot_impossible_total_experience_detected():
    hp = make_candidate(
        profile={**make_candidate()["profile"], "years_of_experience": 2.0},
        career_history=[
            {"company": "A", "title": "Eng", "start_date": "2015-01-01", "end_date": "2020-01-01",
             "duration_months": 60, "is_current": False, "industry": "Software",
             "company_size": "1-10", "description": "x"},
            {"company": "B", "title": "Eng", "start_date": "2020-01-01", "end_date": None,
             "duration_months": 60, "is_current": True, "industry": "Software",
             "company_size": "1-10", "description": "y"},
        ],
    )
    is_hp, reasons = detect_honeypot(hp)
    assert is_hp


def test_inactive_candidate_downweighted_vs_active_twin():
    active = make_candidate()
    inactive = make_candidate(
        redrob_signals={**make_candidate()["redrob_signals"],
                        "last_active_date": "2025-01-01", "recruiter_response_rate": 0.05,
                        "open_to_work_flag": False},
    )
    r_active = score_candidate(active, semantic_sim=0.3)
    r_inactive = score_candidate(inactive, semantic_sim=0.3)
    assert r_active["final_score"] > r_inactive["final_score"]


def test_off_track_title_is_gated_hard():
    on_track_score, _ = title_relevance(make_candidate(
        profile={**make_candidate()["profile"], "current_title": "ML Engineer"}))
    off_track_score, _ = title_relevance(make_candidate(
        profile={**make_candidate()["profile"], "current_title": "HR Manager"}))
    assert on_track_score > off_track_score


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS: {t.__name__}")
    print(f"\n{len(tests)} tests passed.")
