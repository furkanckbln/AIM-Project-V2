import pickle
import torch
import numpy as np
from pathlib import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from pydantic import BaseModel
import asyncio
from fastapi import Request
from fastapi.responses import StreamingResponse
import pandas as pd

from src.model.FraudClassifier import FraudClassifier
from src.rag.rag_pipeline import query as rag_query

BASE_DIR = Path(__file__).resolve().parent.parent.parent

app = FastAPI()

API_DIR = Path(__file__).resolve().parent

app.mount("/static", StaticFiles(directory=str(API_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(API_DIR / "templates"))

# Model ve scaler yükle
model = FraudClassifier()
model.load_state_dict(torch.load(BASE_DIR / "outputs" / "models" / "fraud_classifier.pt", weights_only=True))
model.eval()

with open(BASE_DIR / "outputs" / "models" / "scaler.pkl", "rb") as f:
    scaler = pickle.load(f)


class Transaction(BaseModel):
    features: list[float]  # 30 feature: Time + V1-V28 + Amount


@app.get("/")
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict")
def predict(transaction: Transaction):
    features = np.array(transaction.features).reshape(1, -1)
    features_scaled = scaler.transform(features)
    tensor = torch.tensor(features_scaled, dtype=torch.float32)

    with torch.inference_mode():
        logit = model(tensor)
        prob  = torch.sigmoid(logit).item()

    is_fraud = prob > 0.5

    result = {
        "is_fraud": is_fraud,
        "fraud_probability": round(prob * 100, 2),
    }

    if is_fraud:
        # features sırası: Time(0), V1-V28(1-28), Amount(29)
        time_sec = transaction.features[0]
        amount = transaction.features[29]
        hour = int(time_sec // 3600 % 24)

        if hour < 6:
            time_of_day = "gece"
        elif hour < 12:
            time_of_day = "sabah"
        elif hour < 18:
            time_of_day = "öğlen"
        else:
            time_of_day = "akşam"

        soru = (
            f"Analiz edilen işlem: {time_of_day} saatlerinde ({hour:02d}:00) "
            f"gerçekleşmiş, tutarı {amount:.2f} USD olan bir işlem. "
            f"Model bu işlemi %{round(prob * 100, 1)} olasılıkla fraud olarak işaretledi. "
            f"Bu işlem neden şüpheli olabilir? Benzer fraud vakalarıyla karşılaştır "
            f"ve tutarı, saati ile risk seviyesini göz önünde bulundurarak açıkla."
        )
        result["rag_explanation"] = rag_query(soru)
        result["warning"] = (
            "⚠️ Bu işlem fraud olabilir. Lütfen müşteri temsilcinize ulaşın."
        )

    return result

# Monitoring state
monitoring_state = {"running": False}

@app.get("/admin")
def admin(request: Request):
    return templates.TemplateResponse("admin.html", {"request": request})

@app.post("/monitoring/start")
def start_monitoring():
    monitoring_state["running"] = True
    return {"status": "started"}

@app.post("/monitoring/stop")
def stop_monitoring():
    monitoring_state["running"] = False
    return {"status": "stopped"}

@app.get("/stream")
async def stream(interval: float = 1.0):
    csv_path = BASE_DIR / "data" / "synthetic" / "synthetic_fraud_data.csv"
    df = pd.read_csv(csv_path)

    async def event_generator():
        monitoring_state["running"] = True
        for idx, row in df.iterrows():
            if not monitoring_state["running"]:
                break

            features = [row["Time"]] + [row[f"V{i}"] for i in range(1, 29)] + [row["Amount"]]
            features_array = np.array(features).reshape(1, -1)
            features_scaled = scaler.transform(features_array)
            tensor = torch.tensor(features_scaled, dtype=torch.float32)

            with torch.inference_mode():
                logit = model(tensor)
                prob  = torch.sigmoid(logit).item()

            is_fraud = prob > 0.5
            hour     = int(row["Time"] // 3600 % 24)

            if hour < 6:    time_of_day = "gece"
            elif hour < 12: time_of_day = "sabah"
            elif hour < 18: time_of_day = "öğlen"
            else:           time_of_day = "akşam"

            payload = {
                "idx":               int(idx),
                "amount":            round(float(row["Amount"]), 2),
                "hour":              hour,
                "time_of_day":       time_of_day,
                "fraud_probability": round(prob * 100, 1),
                "is_fraud":          is_fraud,
                "true_label":        int(row["Class"]),
            }

            import json
            yield f"data: {json.dumps(payload)}\n\n"
            await asyncio.sleep(interval)

        yield "data: {\"done\": true}\n\n"
        monitoring_state["running"] = False

    return StreamingResponse(event_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)