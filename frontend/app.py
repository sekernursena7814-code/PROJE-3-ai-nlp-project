from __future__ import annotations

import os
import sys
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

st.set_page_config(
    page_title="NLP duygu analizi",
    page_icon="🤖",
    layout="wide",
)


@st.cache_resource
def get_local_service():
    from backend.model.sentiment import SentimentService

    return SentimentService()


def analyze(text: str) -> tuple[str, float]:
    backend_url = os.getenv("BACKEND_URL", "").strip().rstrip("/")
    if backend_url:
        try:
            response = requests.post(
                f"{backend_url}/predict",
                json={"text": text},
                timeout=10,
            )
            response.raise_for_status()
            payload = response.json()
            return str(payload["label"]), float(payload["score"])
        except (requests.RequestException, KeyError, TypeError, ValueError):
            st.warning(
                "Backend'e ulaşılamadı. Yerel NLP modeli kullanılıyor.",
                icon=":material/warning:",
            )

    result = get_local_service().predict(text)
    return result.label, result.score


robot_col, intro_col = st.columns([1, 6], vertical_alignment="center")
with robot_col:
    st.html("""
        <style>
        @keyframes nlp-robot-bob {
            0%, 100% { transform: translateY(0) rotate(-4deg); }
            50% { transform: translateY(-10px) rotate(4deg); }
        }
        .nlp-robot {
            display: grid;
            place-items: center;
            width: 5rem;
            aspect-ratio: 1;
            margin: 0.25rem auto;
            border: 2px solid #c98214;
            border-radius: 50%;
            background: linear-gradient(145deg, #fff4bf, #f8c64e 55%, #f7a94b);
            box-shadow: 0 0.4rem 1rem #8a5a0033;
            font-size: 3.35rem;
            animation: nlp-robot-bob 2.2s ease-in-out infinite;
        }
        @media (prefers-reduced-motion: reduce) {
            .nlp-robot { animation: none; }
        }
        </style>
        <div class="nlp-robot" role="img" aria-label="Duygu analizi robotu">🤖</div>
    """)
with intro_col:
    st.title("NLP duygu analizi")
    st.caption("Metnini gir; robot yardımcın olumlu, olumsuz veya nötr tonu analiz etsin.")

with st.container(border=True):
    text = st.text_area(
        "Analiz edilecek metin",
        height=180,
        max_chars=10000,
        placeholder="Örneğin: Bu ürün beklediğimden çok daha iyi!",
        key="analysis_text",
    )

    with st.container(horizontal=True, horizontal_alignment="right"):
        clear = st.button("Temizle", icon=":material/delete:")
        analyze_button = st.button(
            "Analiz et",
            icon=":material/psychology:",
            type="primary",
        )

if clear:
    st.session_state.analysis_text = ""
    st.rerun()

if analyze_button:
    if not text.strip():
        st.error("Lütfen analiz etmek için bir metin girin.")
    else:
        with st.spinner("Metin analiz ediliyor..."):
            label, score = analyze(text)

        color = {
            "POZİTİF": "green",
            "NEGATİF": "red",
            "POSITIVE": "green",
            "NEGATIVE": "red",
            "NÖTR": "orange",
        }.get(label, "gray")

        st.subheader("Sonuç")
        left, right = st.columns([1, 3])
        left.metric("Tahmin", label)
        right.progress(score, text=f"Güven skoru: %{score * 100:.1f}")
        st.markdown(f":{color}[**Sınıf:** {label}]")
