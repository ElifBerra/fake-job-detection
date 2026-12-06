import streamlit as st
import joblib
import numpy as np
from scipy.sparse import hstack, csr_matrix
import re
from bs4 import BeautifulSoup

# ── Sayfa ayarları ──────────────────────────────────────────────
st.set_page_config(
    page_title="Sahte İş İlanı Tespiti",
    page_icon="🔍",
    layout="centered"
)

# ── Model yükleme ────────────────────────────────────────────────
@st.cache_resource
def load_models():
    tfidf = joblib.load("outputs/models/tfidf.pkl")
    lr    = joblib.load("outputs/models/lojistik_regresyon.pkl")
    rf    = joblib.load("outputs/models/random_forest.pkl")
    nb    = joblib.load("outputs/models/naive_bayes.pkl")
    return tfidf, {"Lojistik Regresyon": lr, "Random Forest": rf, "Naive Bayes": nb}

def clean_text(text):
    if not text:
        return ""
    soup = BeautifulSoup(str(text), "lxml")
    clean = soup.get_text(separator=" ")
    return re.sub(r'\s+', ' ', clean).strip()

def predict(tfidf, model, text, has_logo, has_questions, telecommuting):
    cleaned = clean_text(text)
    X_tfidf = tfidf.transform([cleaned])
    X_struct = csr_matrix([[telecommuting, has_logo, has_questions]])
    X = hstack([X_tfidf, X_struct])
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0]
    return pred, prob

# ── Arayüz ───────────────────────────────────────────────────────
st.title("🔍 Sahte İş İlanı Tespiti")
st.markdown("İlan bilgilerini girin, model gerçek mi sahte mi olduğunu tahmin etsin.")
st.divider()

tfidf, models = load_models()

# Model seçimi
model_name = st.selectbox("Model Seç", list(models.keys()), index=1)
selected_model = models[model_name]

st.subheader("İlan Bilgileri")

col1, col2 = st.columns(2)
with col1:
    title = st.text_input("İş Başlığı", placeholder="örn: Software Engineer")
    has_logo = st.checkbox("Şirket logosu var", value=True)
with col2:
    location = st.text_input("Konum", placeholder="örn: İstanbul, Türkiye")
    has_questions = st.checkbox("Başvuru soruları var", value=False)

telecommuting = st.checkbox("Uzaktan çalışma imkânı", value=False)

description = st.text_area(
    "İlan Açıklaması *",
    height=200,
    placeholder="İş ilanının tam metnini buraya yapıştırın..."
)

requirements = st.text_area(
    "Gereksinimler",
    height=100,
    placeholder="Aranan nitelikler, deneyim vb."
)

benefits = st.text_area(
    "Yan Haklar",
    height=80,
    placeholder="Sunulan yan haklar..."
)

st.divider()

if st.button("🔎 Analiz Et", type="primary", use_container_width=True):
    full_text = f"{title} {location} {description} {requirements} {benefits}"
    if not full_text.strip():
        st.warning("Lütfen en az bir alan doldurun.")
    else:
        pred, prob = predict(
            tfidf, selected_model, full_text,
            int(has_logo), int(has_questions), int(telecommuting)
        )

        st.subheader("Sonuç")

        if pred == 1:
            st.error("⚠️ Bu ilan **SAHTE** olabilir!")
            confidence = prob[1]
        else:
            st.success("✅ Bu ilan **GERÇEK** görünüyor.")
            confidence = prob[0]

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Güven Skoru", f"%{confidence*100:.1f}")
        with col_b:
            st.metric("Kullanılan Model", model_name)

        st.subheader("Olasılık Dağılımı")
        col_r, col_f = st.columns(2)
        col_r.metric("Gerçek İlan Olasılığı", f"%{prob[0]*100:.1f}")
        col_f.metric("Sahte İlan Olasılığı",  f"%{prob[1]*100:.1f}")

        st.progress(float(prob[1]), text="Sahte olma ihtimali")

st.divider()
st.markdown(
    "<small>EMSCAD veri seti · Ege Üniversitesi · "
    "Lojistik Regresyon / Random Forest / Naive Bayes</small>",
    unsafe_allow_html=True
)
