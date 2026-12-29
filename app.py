from pathlib import Path
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st

from nlp_utils import preprocess

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
FEEDBACK_MODEL_PATH = ART / "model_bundle_feedback.joblib"
BASELINE_MODEL_PATH = ART / "model_bundle.joblib"
FEEDBACK_LOG_PATH = ART / "feedback_log_v2.csv"

st.set_page_config(
    page_title="PLN Mobile Sentiment Analyzer",
    page_icon="⚡",
    layout="centered",
)

@st.cache_resource
def load_model():
    """Prioritaskan model hasil eksperimen feedback; gunakan baseline sebagai fallback."""
    if FEEDBACK_MODEL_PATH.exists():
        bundle_path = FEEDBACK_MODEL_PATH
        model_stage = "Model Linear SVM setelah eksperimen feedback"
    elif BASELINE_MODEL_PATH.exists():
        bundle_path = BASELINE_MODEL_PATH
        model_stage = "Model Linear SVM baseline"
    else:
        raise FileNotFoundError(
            "Model tidak ditemukan. Pastikan artifacts/model_bundle_feedback.joblib "
            "atau artifacts/model_bundle.joblib tersedia."
        )

    bundle = joblib.load(bundle_path)
    return bundle, model_stage, bundle_path.name

try:
    bundle, model_stage, model_filename = load_model()
except Exception as exc:
    st.error(f"Gagal memuat model: {exc}")
    st.stop()

model = bundle["model"]
vectorizer = bundle["vectorizer"]

st.title("⚡ PLN Mobile Sentiment Analyzer")
st.write(
    "Aplikasi analisis sentimen ulasan pengguna PLN Mobile "
    "menggunakan preprocessing teks, TF-IDF, dan Linear SVM."
)
st.caption(f"Model aktif: {model_stage} ({model_filename})")
st.divider()

review = st.text_area(
    "Masukkan ulasan pengguna PLN Mobile:",
    placeholder="Contoh: Aplikasi PLN Mobile sangat membantu dan mudah digunakan.",
    height=150,
)

if st.button("Analisis Sentimen", type="primary"):
    if not review.strip():
        st.warning("Silakan masukkan ulasan terlebih dahulu.")
        st.session_state.pop("prediction", None)
        st.session_state.pop("analyzed_review", None)
        st.session_state["feedback_submitted"] = False
    else:
        clean_text = preprocess(review)
        if not clean_text.strip():
            st.warning("Teks tidak dapat diproses. Masukkan ulasan yang lebih lengkap.")
            st.session_state.pop("prediction", None)
            st.session_state.pop("analyzed_review", None)
            st.session_state["feedback_submitted"] = False
        else:
            features = vectorizer.transform([clean_text])
            st.session_state["prediction"] = model.predict(features)[0]
            st.session_state["analyzed_review"] = review
            st.session_state["feedback_submitted"] = False
            st.session_state.pop("feedback_choice", None)
            st.session_state.pop("corrected_label", None)

if "prediction" in st.session_state:
    prediction = st.session_state["prediction"]
    analyzed_review = st.session_state["analyzed_review"]

    st.subheader("Hasil Analisis")
    if prediction == "positif":
        st.success("Sentimen: POSITIF")
    elif prediction == "negatif":
        st.error("Sentimen: NEGATIF")
    else:
        st.info("Sentimen: NETRAL")

    st.caption(f"Classifier: {bundle.get('model_name', 'Linear SVM')} | Representasi: TF-IDF")
    st.divider()
    st.subheader("Feedback Pengguna")

    if st.session_state.get("feedback_submitted", False):
        st.success("Feedback untuk ulasan ini sudah tercatat.")
    else:
        feedback = st.selectbox(
            "Apakah hasil analisis sudah sesuai?",
            ["Pilih feedback", "Sesuai", "Tidak sesuai"],
            key="feedback_choice",
        )

        corrected_label = ""
        if feedback == "Tidak sesuai":
            corrected_label = st.selectbox(
                "Menurut Anda, sentimen yang benar adalah:",
                ["Pilih label", "negatif", "netral", "positif"],
                key="corrected_label",
            )

        if st.button("Kirim Feedback"):
            if feedback == "Pilih feedback":
                st.warning("Silakan pilih feedback terlebih dahulu.")
            elif feedback == "Tidak sesuai" and corrected_label == "Pilih label":
                st.warning("Silakan pilih label koreksi.")
            else:
                new_row = pd.DataFrame([{
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "teks_ulasan": analyzed_review,
                    "prediksi": prediction,
                    "feedback": feedback,
                    "label_koreksi": (
                        corrected_label if feedback == "Tidak sesuai" else ""
                    ),
                }])
                new_row.to_csv(
                    FEEDBACK_LOG_PATH,
                    mode="a",
                    header=not FEEDBACK_LOG_PATH.exists(),
                    index=False,
                    encoding="utf-8",
                )
                st.session_state["feedback_submitted"] = True
                st.rerun()

st.divider()
st.caption(
    "Catatan: feedback yang masuk disimpan sebagai data koreksi. "
    "Model tidak melakukan pembelajaran otomatis saat pengguna mengirim feedback. "
    "Jalankan train_model_feedback.py untuk melatih ulang model menggunakan koreksi valid."
)
