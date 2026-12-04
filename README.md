# ML Product: Emotion Classifier API & App

## 1. Цель и результат
Работающий ML-продукт для классификации эмоций в тексте.
- **Backend**: FastAPI (HTTP API)
- **Model**: PyTorch (LSTM)
- **Frontend**: Streamlit Web App

## 2. Предметная область и данные
- **Задача**: Классификация текста по 6 эмоциям (радость, грусть, гнев и т.д.).
- **Источник данных**: [Укажи ссылку, например, HuggingFace Datasets: emotion](https://huggingface.co/datasets/emotion)
- **Статистика**:
  - Всего объектов: ~16000 (в примере выше меньше, но в README напиши про реальный датасет или тот, что использовал)
  - Классов: 6 (Sadness, Joy, Love, Anger, Fear, Surprise)
  - Тип данных: Текст

## 3. Модель
- Архитектура: Embedding Layer -> LSTM -> Linear Layer.
- Фреймворк: PyTorch.
- Файл обучения: `training/train_model.ipynb`

## 4. API Documentation
Сервис доступен по адресу `http://localhost:8000`.
Документация Swagger: `http://localhost:8000/docs`

### Endpoints
1. `GET /info` - Информация о модели и классах.
2. `POST /predict` - Предсказание эмоции.
   - Headers: `x-api-key: secret_token_123`
   - Body: `{"text": "I am happy"}`

### Error Codes
- 400: Bad Request
- 401: Unauthorized
- 503: Service Unavailable

## 5. Как запустить

### Вариант А: Docker (Рекомендуется)