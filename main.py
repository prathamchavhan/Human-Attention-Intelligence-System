from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import joblib
import os

app = FastAPI(title="Human Attention Prediction API")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "models/attention_model.pkl"))


class UserBehavior(BaseModel):
    screen_time_hours: float
    app_usage_minutes: float
    data_usage: float
    num_apps: int
    sleep_hours: float
    stress_level: int
    physical_activity: int
    sleep_quality: int
    depression: int
    anxiety: int
    panic_attack: int
    mental_fatigue: int


@app.get("/")
def root():
    return {"status": "Backend running"}



def generate_suggestions(d: UserBehavior):
    tips = []

    if d.screen_time_hours > 6:
        tips.append("Reduce daily screen time using Pomodoro or focus blocks.")

    if d.sleep_hours < 7:
        tips.append("Increase sleep duration to at least 7–8 hours.")

    if d.stress_level > 6:
        tips.append("Practice stress-reduction techniques like meditation.")

    if d.mental_fatigue > 4:
        tips.append("Take regular breaks and avoid multitasking.")

    if d.app_usage_minutes > 180:
        tips.append("Limit social media and short-form content usage.")

    return tips



@app.post("/predict")
def predict_attention(data: UserBehavior):
    X = np.array([[
        data.screen_time_hours,
        data.app_usage_minutes,
        data.data_usage,
        data.num_apps,
        data.sleep_hours,
        data.stress_level,
        data.physical_activity,
        data.sleep_quality,
        data.depression,
        data.anxiety,
        data.panic_attack,
        data.mental_fatigue
    ]])

    score = float(model.predict(X)[0])

    return {
        "attention_score": round(score, 2),
        "risk_level": (
            "High" if score < 40 else
            "Medium" if score < 70 else
            "Low"
        ),
        "suggestions": generate_suggestions(data)
    }
