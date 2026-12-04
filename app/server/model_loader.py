import torch
import torch.nn as nn
import joblib
import os

# Определяем архитектуру модели прямо здесь, чтобы не зависеть от импортов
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

class ModelManager:
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.classes = []  # Пока пустой
        self.is_ready = False

    def load(self, model_path, params_path, prep_path, class_names_path):
        try:
            # 1. Загружаем параметры архитектуры
            params = torch.load(params_path, map_location=torch.device('cpu'), weights_only=False)
            
            # 2. Загружаем препроцессор (словарь слов)
            self.preprocessor = joblib.load(prep_path)
            
            # 3. Загружаем имена классов из файла
            self.classes = joblib.load(class_names_path)
            
            # 4. Создаем и загружаем веса модели
            self.model = TextClassifier(**params)
            self.model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu'), weights_only=False))
            self.model.eval()  # Режим оценки
            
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
            
            # Получаем название класса по индексу
            pred_class_name = self.classes[predicted_idx.item()]
            
            return {
                "prediction": pred_class_name,
                "confidence": float(confidences.item()),
                "all_probabilities": {cls: float(prob) for cls, prob in zip(self.classes, probabilities[0].tolist())}
            }

# Создаем глобальный экземпляр менеджера (это важно!)
manager = ModelManager()