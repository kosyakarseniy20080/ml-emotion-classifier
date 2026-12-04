import torch
import torch.nn as nn
import joblib
import os
from fastapi import FastAPI, HTTPException, Header, Depends
from pydantic import BaseModel

# === АРХИТЕКТУРА МОДЕЛИ ===
class TextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, (hidden, cell) = self.lstm(embedded)
        out = self.fc(hidden[-1]) 
        return out

# === МЕНЕДЖЕР МОДЕЛИ ===
class ModelManager:
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.classes = []
        self.is_ready = False

    def load(self):
        try:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(base_dir, "model_artifacts", "model.pth")
            params_path = os.path.join(base_dir, "model_artifacts", "model_params.pth")
            prep_path = os.path.join(base_dir, "model_artifacts", "preprocessor.pkl")
            class_names_path = os.path.join(base_dir, "model_artifacts", "class_names.pkl")
            
            params = torch.load(params_path, map_location=torch.device('cpu'), weights_only=False)
            self.preprocessor = joblib.load(prep_path)
            self.classes = joblib.load(class_names_path)
            
            self.model = TextClassifier(**params)
            self.model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu'), weights_only=False))
            self.model.eval()
            
            self.is_ready = True
            print(f"✅ Model loaded successfully! Classes: {self.classes}")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise e

    def predict(self, input_tensor):
        if not self.is_ready:
            raise Exception("Model not ready")
        
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidences, predicted_idx = torch.max(probabilities, 1)
            
            return {
                "prediction": self.classes[predicted_idx.item()],
                "confidence": float(confidences.item()),
                "all_probabilities": {cls: float(prob) for cls, prob in zip(self.classes, probabilities[0].tolist())}
            }

# === ПРЕДОБРАБОТКА ТЕКСТА ===
def preprocess_text(text, preprocessor, max_len=50):
    word2idx = preprocessor['word2idx']
    tokens = text.lower().split()
    indices = [word2idx.get(t, 0) for t in tokens]
    if len(indices) < max_len:
        indices += [0] * (max_len - len(indices))
    else:
        indices = indices[:max_len]
    return torch.tensor([indices], dtype=torch.long)

# === FASTAPI ПРИЛОЖЕНИЕ ===
app = FastAPI(title="ML Emotion Classifier API")

API_TOKEN = os.getenv("API_TOKEN", "secret_token_123")
manager = ModelManager()

@app.on_event("startup")
def startup_event():
    manager.load()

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

# === ЗАПУСК ===
if __name__ == "__main__":
    import uvicorn
    print("🚀 Запускаю ML API сервер...")
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)