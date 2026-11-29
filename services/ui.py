"""The UI sends raw English review text to the measured gateway only."""
import os

import httpx
import streamlit as st

st.set_page_config(page_title="Amazon Reviews · Sentiment", page_icon="💬")
st.title("Тональность отзыва Amazon")
st.caption("Англоязычные отзывы · 0 — negative, 1 — positive")
with st.form("review"):
    text = st.text_area("Отзыв на английском", value="The product arrived quickly and works perfectly.", height=150, max_chars=10000)
    submitted = st.form_submit_button("Определить тональность")
if submitted:
    if not text.strip():
        st.error("Введите текст отзыва.")
    else:
        try:
            response = httpx.post(os.environ.get("GATEWAY_URL", "http://gateway:8090") + "/predict", json={"text": text}, timeout=35)
            response.raise_for_status()
            result = response.json()
            st.subheader("Положительный" if result["prediction"] == 1 else "Отрицательный")
            st.metric("Вероятность positive", f'{result["probability_positive"]:.1%}')
            st.write("Версия:", result["model_version"])
            st.code(result["model_id"], language=None)
            st.json(result)
        except (httpx.HTTPError, ValueError, KeyError):
            st.error("Сервис модели недоступен. Проверьте /ready шлюза и логи ClearML Serving / Triton.")
