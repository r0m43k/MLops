"""The UI sends raw English review text to the measured gateway only."""
import os

import httpx
import streamlit as st

st.set_page_config(page_title="Тональность отзыва")
st.title("Тональность отзыва")
with st.form("review"):
    text = st.text_area("Отзыв на английском", value="The product arrived quickly and works perfectly.",
                        height=150, max_chars=10000)
    submitted = st.form_submit_button("Проверить")
if submitted:
    if not text.strip():
        st.error("Введите текст отзыва.")
    else:
        try:
            response = httpx.post(os.environ.get("GATEWAY_URL", "http://gateway:8090") + "/predict",
                                  json={"text": text}, timeout=35)
            response.raise_for_status()
            result = response.json()
            positive = result["prediction"] == 1
            confidence = result["probability_positive"] if positive else 1 - result["probability_positive"]
            st.subheader("Положительный" if positive else "Отрицательный")
            st.caption(f"Уверенность {confidence:.0%} · модель {result['model_version']}")
            with st.expander("Ответ API"):
                st.json(result)
        except (httpx.HTTPError, ValueError, KeyError):
            st.error("Модель сейчас недоступна, попробуйте через минуту.")
