import streamlit as st
import requests
import os

# URL API (берем из ENV или дефолт)
API_URL = os.getenv("API_URL", "http://localhost:8000")
API_KEY = os.getenv("API_KEY", "secret_token_123")

st.set_page_config(page_title="Emotion Detector", layout="centered")

st.title("🧠 AI Emotion Classifier")
st.write("Введите текст, чтобы определить эмоцию.")

text_input = st.text_area("Ваш текст:", height=150)

if st.button("Анализировать"):
    if not text_input:
        st.error("Пожалуйста, введите текст.")
    else:
        with st.spinner("Обработка..."):
            try:
                headers = {"x-api-key": API_KEY}
                response = requests.post(f"{API_URL}/predict", json={"text": text_input}, headers=headers)
                
                if response.status_code == 200:
                    data = response.json()
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric(label="Эмоция", value=data['prediction'].upper())
                    with col2:
                        st.metric(label="Уверенность", value=f"{data['confidence']:.2%}")
                    
                    st.bar_chart(data['all_probabilities'])
                    
                elif response.status_code == 401:
                    st.error("Ошибка авторизации. Проверьте ключ.")
                else:
                    st.error(f"Ошибка сервера: {response.status_code}")
                    
            except requests.exceptions.ConnectionError:
                st.error("Не удалось подключиться к API. Запущен ли сервер?")
            except Exception as e:
                st.error(f"Произошла ошибка: {str(e)}")
                