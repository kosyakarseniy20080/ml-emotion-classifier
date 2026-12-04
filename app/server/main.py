from fastapi import FastAPI, HTTPException, Header, Depends
from pydantic import BaseModel
import os
from model_loader import manager
from utils import preprocess_text

app = FastAPI(title="ML Emotion Classifier API")

# API Token для авторизации
API_TOKEN = os.getenv("API_TOKEN", "secret_token_123")

# Конфигурация путей к файлам модели
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "model_artifacts", "model.pth")
PARAMS_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "model_artifacts", "model_params.pth")
PREP_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "model_artifacts", "preprocessor.pkl")
CLASS_NAMES_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "model_artifacts", "class_names.pkl")

# Загрузка модели при старте
@app.on_event("startup")
def startup_event():
    manager.load(MODEL_PATH, PARAMS_PATH, PREP_PATH, CLASS_NAMES_PATH)

# Авторизация
def verify_token(x_api_key: str = Header(None)):
    if x_api_key != API_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid or missing API Key")
    return True

class PredictRequest(BaseModel):
    text: str

@app.get("/info")
def get_info():
    if not manager.is_ready:
        raise HTTPException(status_code=503, detail="Model is loading...")
    return {
        "classes": manager.classes,
        "input_type": "text",
        "max_length": 50
    }

@app.post("/predict")
def predict(request: PredictRequest, authorized: bool = Depends(verify_token)):
    if not manager.is_ready:
        raise HTTPException(status_code=503, detail="Model not ready")
    
    if not request.text or len(request.text.strip()) == 0:
        raise HTTPException(status_code=400, detail="Empty input")
        
    if len(request.text) > 5000:
        raise HTTPException(status_code=413, detail="Text too long")

    try:
        input_tensor = preprocess_text(request.text, manager.preprocessor)
        result = manager.predict(input_tensor)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail="Internal prediction error")