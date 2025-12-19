from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import joblib
import os

# ================= APP =================
app = FastAPI(title="Human Behavior Intelligence API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================= LOAD MODEL =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models/attention_model_final.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models/scaler.pkl")

attention_model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# ================= FEATURE ORDER (CRITICAL) =================
FEATURES = [
    "avg_key_hold",
    "tab_switches",
    "typing_focus_score",
    "video_focus_score",
    "interaction_focus_score",
    "idle_time_seconds",
    "video_watch_time",
    "video_pauses",
    "mouse_activity"
]

# ================= INPUT SCHEMA =================
class UserBehavior(BaseModel):
    avg_key_hold: float
    tab_switches: int
    typing_focus_score: float
    video_focus_score: float
    interaction_focus_score: float
    idle_time_seconds: float
    video_watch_time: float
    video_pauses: int
    mouse_activity: int

# ================= ROOT =================
@app.get("/")
def root():
    return {"status": "Human Behavior Intelligence API running"}

# ================= HELPER FUNCTIONS =================
def compute_sleep_score(d: UserBehavior):
    score = (
        100
        - d.video_watch_time * 0.08
        - d.video_pauses * 2
        - d.idle_time_seconds * 0.1
    )
    return max(0, min(100, score))


def compute_timepass_score(d: UserBehavior):
    score = (
        d.video_watch_time * 0.15
        + d.tab_switches * 3
        + (1000 - d.mouse_activity) * 0.02
    )
    return max(0, min(100, score))


def generate_suggestions(attn, sleep, timepass):
    tips = []

    if attn < 40:
        tips.append("Low attention detected. Reduce multitasking and use focus sessions.")

    if sleep < 50:
        tips.append("Sleep quality may be affected. Avoid screens before bedtime.")

    if timepass > 60:
        tips.append("High distraction detected. Limit entertainment during work hours.")

    if attn >= 70:
        tips.append("Good focus detected. Maintain your current habits.")

    return tips

# ================= UNIFIED PREDICTION =================
@app.post("/predict")
def predict(data: UserBehavior):
    try:
        # --- Build input vector safely ---
        X = np.array([[getattr(data, f) for f in FEATURES]])

        # --- Scale ---
        X_scaled = scaler.transform(X)

        # --- Attention Prediction (ML) ---
        attention_score = float(attention_model.predict(X_scaled)[0])

        # --- Derived Intelligence ---
        sleep_score = compute_sleep_score(data)
        timepass_score = compute_timepass_score(data)

        return {
            "attention": {
                "score": round(attention_score, 2),
                "level": (
                    "High" if attention_score < 40 else
                    "Medium" if attention_score < 70 else
                    "Low"
                )
            },
            "sleep": {
                "score": round(sleep_score, 2),
                "status": "Disturbed" if sleep_score < 50 else "Normal"
            },
            "timepass": {
                "score": round(timepass_score, 2),
                "habit": "Poor" if timepass_score > 60 else "Healthy"
            },
            "suggestions": generate_suggestions(
                attention_score, sleep_score, timepass_score
            )
        }

    except Exception as e:
        return {
            "error": "Prediction failed",
            "details": str(e)
        }
