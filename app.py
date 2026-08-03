import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from pathlib import Path

app = FastAPI(title="Customer churn model prediction API", version="1.0")
from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "models" / "customer_churn_model.pkl")
label_encoder = joblib.load(BASE_DIR / "models" / "label_encoder.pkl")
class InputData(BaseModel):
    gender: str
    seniorcitizen: int
    partner: str
    dependents: str
    tenure: int
    phoneservice: str
    multiplelines: str
    internetservice: str
    onlinesecurity: str
    onlinebackup: str
    deviceprotection: str
    techsupport: str
    streamingtv: str
    streamingmovies: str
    contract: str
    paperlessbilling: str
    paymentmethod: str
    monthlycharges: float
    totalcharges: float

@app.get("/home")
def home():
    return {"message": "healthy"}

@app.post("/predict")
def predict(data: InputData):
    input_df = pd.DataFrame([data.model_dump(by_alias=False)])
    prediction = model.predict(input_df)[0]
    prediction_label = label_encoder.inverse_transform([int(prediction)])[0]
    return {"prediction": str(prediction_label)}
