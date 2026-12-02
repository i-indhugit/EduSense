"""
Tests for EduSense Lightweight Metadata & Aggregated Analytics Backend
"""

import os
import sys
from pathlib import Path
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from backend.main import app

client = TestClient(app)


def test_read_root():
    resp = client.get("/")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "Online"
    assert data["inference_location"] == "browser"


def test_health_check():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["inference_location"] == "browser"


def test_system_status():
    resp = client.get("/system/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["system"] == "EduSense"
    assert "memory_mb" in data
    assert "cpu_percent" in data


def test_create_session_and_ingest_analytics():
    sess_resp = client.post("/api/sessions", json={"title": "CS101 Lecture", "course_code": "CS101"})
    assert sess_resp.status_code == 200
    session_id = sess_resp.json()["session_id"]
    assert session_id.startswith("session-")

    payload = {
        "session_id": session_id,
        "eci_score": 81.5,
        "eci_status": "High Engagement Behavior",
        "avg_attention": 84.0,
        "avg_engagement": 80.5,
        "avg_participation": 75.0,
        "avg_confusion": 14.0,
        "drowsy_count": 0,
        "hand_raise_count": 1,
        "live_detected_persons": 2,
        "valid_face_count": 2,
        "active_tracks": 2,
        "fps": 10.0,
        "latency_ms": 28.4,
    }
    ingest = client.post("/api/analytics", json=payload)
    assert ingest.status_code == 200
    assert ingest.json()["accepted"] is True

    latest = client.get("/api/analytics/latest").json()
    assert latest["latest"]["eci_score"] == 81.5
    assert latest["latest"]["valid_face_count"] == 2


def test_classroom_and_dashboard_read_endpoints():
    c_resp = client.get("/classroom")
    assert c_resp.status_code == 200
    assert "eci_score" in c_resp.json()

    d_resp = client.get("/dashboard")
    assert d_resp.status_code == 200
    assert d_resp.json()["inference_location"] == "browser"


def test_gemini_report_endpoint_and_fallback():
    # Test fallback & schema validation when GEMINI_API_KEY is unset/mocked
    payload = {
        "total_students": 20,
        "valid_observations": 16,
        "looking_toward_front": 12,
        "looking_away": 4,
        "hand_raised": 2,
        "insufficient_evidence": 4,
        "drowsy_count": 1,
        "phone_distracted": 0,
        "avg_attention_score": 78.5,
        "avg_confusion_index": 22.0,
        "user_query": "How is student participation today?",
    }
    resp = client.post("/api/gemini/report", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "headline" in data
    assert "observations_summary" in data
    assert isinstance(data["pedagogical_recommendations"], list)
    assert len(data["pedagogical_recommendations"]) > 0
    assert "limitations_and_uncertainty" in data
    assert "visual cues" in data["limitations_and_uncertainty"].lower()

    # Test latest report getter
    latest_rep = client.get("/api/gemini/latest-report")
    assert latest_rep.status_code == 200
    assert "observations_summary" in latest_rep.json()


def test_gemini_anti_hallucination_guardrails():
    from backend.gemini_service import (
        AggregateClassroomInput,
        extract_valid_student_ids,
        generate_fallback_report,
        generate_gemini_report,
        sanitize_anti_hallucination,
    )

    # 1. Zero students guardrail
    zero_input = AggregateClassroomInput(total_students=0)
    zero_rep = generate_gemini_report(zero_input)
    assert zero_rep.headline == "No Students Detected"
    assert "zero students" in zero_rep.observations_summary.lower()

    # 2. Extract valid student IDs
    summaries = [
        "Student 01: state=ATTENTIVE (att=85%)",
        "Student 02: state=MODERATE (att=55%)",
    ]
    valid_ids = extract_valid_student_ids(summaries)
    assert valid_ids == {"Student 01", "Student 02"}

    # 3. Sanitize hallucinated Student IDs (e.g. Student 09 not in telemetry)
    hallucinated_text = "Check in with Student 09 and acknowledge Student 01."
    sanitized = sanitize_anti_hallucination(hallucinated_text, valid_ids, drowsy_count=0, phone_count=0)
    assert "Student 09" not in sanitized
    assert "Student 01" in sanitized


def test_security_and_privacy_hardening():
    from backend.gemini_service import _validate_api_key, _prune_cache, _cache
    from backend.main import _sessions

    # 1. API key format validation (reject command injection / malformed keys)
    assert _validate_api_key("AIzaSyValidKey1234567890_-") is not None
    assert _validate_api_key("; rm -rf /; evil_key") is None
    assert _validate_api_key("<script>alert(1)</script>") is None

    # 2. Session storage bounded anti-DoS
    for i in range(60):
        client.post("/api/sessions", json={"title": f"Session {i}"})
    assert len(_sessions) <= 50

    # 3. Cache pruning bounded
    import time
    now = time.time()
    for i in range(95):
        _cache[f"key_{i}"] = (now, {"sample": i})
    assert len(_cache) >= 95
    _prune_cache(now)
    assert len(_cache) <= 80


def test_gemini_live_structured_json_invalid_json_quota_and_insufficient_data(monkeypatch):
    import json
    import backend.gemini_service as gs

    # Clear cache & throttle for isolated test runs
    gs._cache.clear()
    gs._last_call_time = 0.0

    # Scenario 11: Insufficient live data (students tracked, 0 valid observations)
    insuff_payload = gs.AggregateClassroomInput(
        session_id="sess-insuff",
        total_students=2,
        total_unique_students=2,
        valid_observations=0,
        insufficient_evidence=2,
        student_timelines=[
            gs.StudentTimelineInput(
                student_id="Student 01",
                first_seen="10:00:00",
                last_seen="10:00:05",
                duration_sec=5,
                valid_observations=0,
                insufficient_observations=2,
                timeline_events=["[10:00:00] Insufficient Evidence"],
            )
        ],
    )
    insuff_rep = gs.generate_gemini_report(insuff_payload)
    assert insuff_rep.available is False
    assert insuff_rep.insufficient_data_warning is True
    assert "insufficient" in insuff_rep.headline.lower()

    # Scenario 10: Mock Gemini returning invalid JSON -> safely handled as unavailable
    class _FakeResp:
        def __init__(self, text):
            self.text = text

    class _FakeModels:
        def __init__(self, mode="invalid_json"):
            self.mode = mode

        def generate_content(self, **kwargs):
            if self.mode == "invalid_json":
                return _FakeResp("{not valid json")
            if self.mode == "quota_429":
                raise RuntimeError("429 RESOURCE_EXHAUSTED quota limit exceeded")
            # Scenario 12: Valid JSON with hallucinated Student 99 & unsupported drowsy/phone claims
            return _FakeResp(
                json.dumps(
                    {
                        "headline": "Session Trend Report",
                        "session_summary": "Student 01 stayed attentive; check Student 99 too.",
                        "classroom_observations": [
                            "Front gaze stayed high.",
                            "Multiple students used their phone during lecture.",
                        ],
                        "observed_trends": ["Attention rose from 70% at 10:00:00 to 85% at 10:00:20."],
                        "supporting_timestamps": ["10:00:00", "10:00:20"],
                        "student_insights": [
                            {
                                "student_id": "Student 01",
                                "summary": "Consistent forward gaze.",
                                "observed_pattern": "Board gaze steady",
                                "cautious_suggestion": "Maintain current pace.",
                            },
                            {
                                "student_id": "Student 99",
                                "summary": "Hallucinated student",
                                "observed_pattern": "None",
                                "cautious_suggestion": "None",
                            },
                        ],
                        "recommendations": [
                            {
                                "recommendation": "Tell students to put their cell phone away.",
                                "rationale": "Phone hallucination",
                                "supporting_evidence": "none",
                            },
                            {
                                "observation": "Forward board gaze sustained with rising average attention.",
                                "supporting_evidence": "avg_attention=85% at 10:00:20",
                                "rationale": "Attention climbed between 10:00:00 and 10:00:20.",
                                "recommendation": "Keep current pacing based on rising front gaze.",
                                "limitation": "Visual cues alone cannot verify internal understanding.",
                            },
                        ],
                        "limitations": "Visual cues only.",
                        "confidence_and_data_quality": "Mean confidence 91%.",
                        "answer_to_query": None,
                    }
                )
            )

    class _FakeClient:
        def __init__(self, mode):
            self.models = _FakeModels(mode)

    base_live_payload = gs.AggregateClassroomInput(
        session_id="sess-live-test",
        observation_start_time="10:00:00",
        observation_end_time="10:00:20",
        total_students=1,
        total_unique_students=1,
        total_observations_recorded=4,
        valid_observations=1,
        looking_toward_front=1,
        drowsy_count=0,
        phone_distracted=0,
        avg_attention_score=85.0,
        avg_confusion_index=10.0,
        avg_confidence_pct=91.0,
        gaze_distribution={"Looking at Board": 4},
        head_pose_distribution={"Forward": 4},
        posture_distribution={"Upright": 4},
        eye_closure_summary={"Alert (Eyes Open)": 4},
        trend_snapshots=[
            gs.TrendSnapshotInput(time="10:00:00", attention=70.0, engagement=68.0, confusion=15.0),
            gs.TrendSnapshotInput(time="10:00:20", attention=85.0, engagement=82.0, confusion=10.0),
        ],
        student_timelines=[
            gs.StudentTimelineInput(
                student_id="Student 01",
                first_seen="10:00:00",
                last_seen="10:00:20",
                duration_sec=20,
                valid_observations=4,
                insufficient_observations=0,
                avg_confidence_pct=91.0,
                timeline_events=["[10:00:00 - 10:00:20] state=ATTENTIVE, gaze=Looking at Board"],
            )
        ],
    )

    monkeypatch.setattr(gs, "_get_genai_client", lambda: _FakeClient("invalid_json"))
    gs._last_call_time = 0.0
    inv_rep = gs.generate_gemini_report(base_live_payload)
    assert inv_rep.available is False
    assert "invalid json" in inv_rep.fallback_guidance.fallback_reason.lower()

    # Scenario 9b: Quota 429 error handled cleanly
    monkeypatch.setattr(gs, "_get_genai_client", lambda: _FakeClient("quota_429"))
    gs._last_call_time = 0.0
    q_rep = gs.generate_gemini_report(base_live_payload)
    assert q_rep.available is False
    assert "429" in q_rep.fallback_guidance.fallback_reason

    # Scenario 12: Valid structured Gemini response with hallucination & unsupported claim scrubbing
    monkeypatch.setattr(gs, "_get_genai_client", lambda: _FakeClient("hallucination_test"))
    gs._last_call_time = 0.0
    ok_rep = gs.generate_gemini_report(base_live_payload)
    assert ok_rep.available is True
    assert "Student 99" not in ok_rep.session_summary
    assert [si.student_id for si in ok_rep.student_insights] == ["Student 01"]
    assert all("phone" not in r.recommendation.lower() for r in ok_rep.recommendations)
    assert all("phone" not in o.lower() for o in ok_rep.classroom_observations)
    assert ok_rep.supporting_timestamps == ["10:00:00", "10:00:20"]
    assert len(ok_rep.recommendations) == 1
    assert ok_rep.recommendations[0].observation.startswith("Forward board gaze")
    assert "internal understanding" in ok_rep.recommendations[0].limitation



