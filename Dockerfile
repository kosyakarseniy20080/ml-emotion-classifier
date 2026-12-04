FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server/ ./server/
COPY model_artifacts/ ./model_artifacts/
# Копируем модуль обучения, чтобы импортировать класс модели
COPY training/ ./training/ 

ENV MODEL_PATH=./model_artifacts/model.pth
ENV PARAMS_PATH=./model_artifacts/model_params.pth
ENV PREP_PATH=./model_artifacts/preprocessor.pkl
ENV API_TOKEN=secret_token_123

EXPOSE 8000

CMD ["uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "8000"]