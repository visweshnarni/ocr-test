import os
import json
from datetime import datetime
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai

# --------------------------------------------------
# ENV + GEMINI CLIENT
# --------------------------------------------------

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY not found in environment")

client = genai.Client(api_key=GEMINI_API_KEY)

app = FastAPI(title="Outpass Intelligent Validation System")

# --------------------------------------------------
# DATA MODELS
# --------------------------------------------------

class LocationData(BaseModel):
    is_on_campus: bool
    distance_from_gate_km: float

class StudentContext(BaseModel):
    roll_number: str
    attendance_percentage: float
    past_30_days_count: int
    religion: Optional[str] = None

class OutpassRequest(BaseModel):
    reason_category: str
    reason: str
    date_from: datetime
    date_to: datetime
    has_document: bool
    document_text: Optional[str] = None

class ValidationInput(BaseModel):
    student: StudentContext
    request: OutpassRequest
    location: LocationData
    semester_end_date: datetime

# --------------------------------------------------
# CORE LOGIC
# --------------------------------------------------

def calculate_academic_risk(attendance: float, semester_end: datetime) -> float:
    days_left = (semester_end.replace(tzinfo=None) - datetime.now()).days
    days_left = max(1, days_left)

    base_risk = max(0, (85 - attendance) * 4)

    if days_left < 20 and attendance < 80:
        base_risk *= 1.5

    return min(100, base_risk)

def calculate_logistics_risk(request: OutpassRequest, location: LocationData) -> float:
    risk = 0
    hour = request.date_from.hour

    if 9 <= hour <= 16:
        risk += 40

    if not location.is_on_campus:
        risk += 50

    return min(100, risk)

# --------------------------------------------------
# GEMINI AI REASONING
# --------------------------------------------------

async def get_ai_reasoning(request: OutpassRequest):
    prompt = f"""
You are a strict college warden.

Analyze this outpass request and return ONLY valid JSON.

Category: {request.reason_category}
Reason: "{request.reason}"
Document Provided: {"Yes" if request.has_document else "No"}
Document Content: "{request.document_text or 'N/A'}"

Return JSON exactly in this format:
{{
  "is_emergency": true/false,
  "reason_risk": number between 0 and 100,
  "doc_relevancy": number between 0 and 100,
  "is_vague": true/false,
  "explanation": "short explanation"
}}
"""

    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )

        clean = response.text.strip().replace("```json", "").replace("```", "")
        return json.loads(clean)

    except Exception as e:
        print("Gemini error:", e)
        return {
            "is_emergency": False,
            "reason_risk": 50,
            "doc_relevancy": 50,
            "is_vague": True,
            "explanation": "AI Service Unavailable"
        }

# --------------------------------------------------
# API ENDPOINT
# --------------------------------------------------

@app.post("/validate-outpass")
async def validate_outpass(data: ValidationInput):

    a_risk = calculate_academic_risk(
        data.student.attendance_percentage,
        data.semester_end_date
    )

    b_risk = min(100, data.student.past_30_days_count * 20)
    l_risk = calculate_logistics_risk(data.request, data.location)

    ai = await get_ai_reasoning(data.request)

    reason_text = data.request.reason.strip().lower()

    # --------------------------------------------------
    # 🔥 HARD RULES (MOST IMPORTANT FIX)
    # --------------------------------------------------

    # Explicit useless / vague reasons → instant reject
    useless_reasons = {
        "i want to go outside",
        "just going out",
        "outing",
        "personal work",
        "timepass"
    }

    if reason_text in useless_reasons:
        return {
            "final_score": 85,
            "category": "REJECT_IMMEDIATELY",
            "is_emergency": False,
            "breakdown": {
                "academic_risk": a_risk,
                "behavioral_risk": b_risk,
                "logistics_risk": l_risk,
                "ai_reason_risk": 90,
                "ai_doc_risk": 0
            },
            "explanation": "Vague personal reason without justification"
        }

    # Vague reasons must always be high risk
    if ai["is_vague"]:
        ai["reason_risk"] = max(ai["reason_risk"], 70)

    # Personal + no document → penalize
    if (
        data.request.reason_category.lower() == "personal"
        and not data.request.has_document
    ):
        ai["reason_risk"] = max(ai["reason_risk"], 60)

    # Minimum AI risk floor (LLM safety net)
    ai["reason_risk"] = max(ai["reason_risk"], 30)

    # --------------------------------------------------
    # RELIGIOUS OVERRIDE
    # --------------------------------------------------

    is_friday = data.request.date_from.weekday() == 4
    is_namaz = "namaz" in reason_text or "mosque" in reason_text
    religious_override = is_friday and is_namaz

    # --------------------------------------------------
    # FINAL SCORING
    # --------------------------------------------------

    total_score = (
        (a_risk * 0.30) +
        (b_risk * 0.20) +
        (l_risk * 0.15) +
        (ai["reason_risk"] * 0.25) +
        (ai["doc_relevancy"] * 0.10)
    )

    if ai["is_emergency"]:
        total_score *= 0.3

    if religious_override:
        total_score = max(5, total_score - 60)

    if total_score > 75:
        category = "REJECT_IMMEDIATELY"
    elif total_score > 45:
        category = "MANUAL_FACULTY_CALL"
    else:
        category = "AUTOMATED_CALL_ELIGIBLE"

    return {
        "final_score": round(total_score, 2),
        "category": category,
        "is_emergency": ai["is_emergency"],
        "breakdown": {
            "academic_risk": a_risk,
            "behavioral_risk": b_risk,
            "logistics_risk": l_risk,
            "ai_reason_risk": ai["reason_risk"],
            "ai_doc_risk": ai["doc_relevancy"]
        },
        "explanation": ai["explanation"]
    }

# --------------------------------------------------
# RUN
# --------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
