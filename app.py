"""
Streamlit Web Arayuzu - Sahte Is Ilani Tespiti
Kullanici bir is ilani metnini girer, secilen model
ilanin sahte mi gercek mi oldugunu tahmin eder.
Calistirma: python -m streamlit run app.py
"""

import streamlit as st
import joblib
import numpy as np
from scipy.sparse import hstack, csr_matrix
import re
from bs4 import BeautifulSoup

# Sayfa Ayarlari
st.set_page_config(
    page_title="Sahte Is Ilani Tespiti",
    page_icon="🔍",
    layout="centered"
)

# Model Yukleme
@st.cache_resource  # Modelleri bir kez yukle, her istekte yeniden yukleme
def load_models():
    """Egitilmis TF-IDF ve uc siniflandirma modelini yukler."""
    tfidf = joblib.load("outputs/models/tfidf.pkl")
    lr    = joblib.load("outputs/models/lojistik_regresyon.pkl")
    rf    = joblib.load("outputs/models/random_forest.pkl")
    nb    = joblib.load("outputs/models/naive_bayes.pkl")
    return tfidf, {"Lojistik Regresyon": lr, "Random Forest": rf, "Naive Bayes": nb}

def clean_text(text):
    """Kullanicinin girdigi metni HTML ve fazla bosluklardan temizler."""
    if not text:
        return ""
    soup = BeautifulSoup(str(text), "lxml")
    clean = soup.get_text(separator=" ")
    return re.sub(r'\s+', ' ', clean).strip()

def predict(tfidf, model, text, has_logo, has_questions, telecommuting):
    """
    Girilen metni TF-IDF ile vektorlestirir,
    yapisal ozelliklerle birlestir ve tahmin uretir.
    """
    cleaned = clean_text(text)
    # Metni TF-IDF matrisine donustur (egitimdeki kelime dagilimi kullanilir)
    X_tfidf = tfidf.transform([cleaned])
    # Yapisal ozellikleri seyrek matrise cevir
    X_struct = csr_matrix([[telecommuting, has_logo, has_questions]])
    # TF-IDF + yapisal ozellikleri yan yana birlestir
    X = hstack([X_tfidf, X_struct])
    pred = model.predict(X)[0]           # 0 veya 1
    prob = model.predict_proba(X)[0]     # [gercek olasiligi, sahte olasiligi]
    return pred, prob

# Arayuz
st.title("🔍 Sahte Is Ilani Tespiti")
st.markdown("Ilan bilgilerini girin, model gercek mi sahte mi oldugunu tahmin etsin.")
st.divider()

# Modelleri yukle
tfidf, models = load_models()

# Kullanici model secer - varsayilan: Random Forest (en iyi F1 skoru)
model_name = st.selectbox("Model Sec", list(models.keys()), index=1)
selected_model = models[model_name]

st.subheader("Ilan Bilgileri")

# Iki sutunlu duzen
col1, col2 = st.columns(2)
with col1:
    title = st.text_input("Is Basligi", placeholder="orn: Software Engineer")
    # has_company_logo: Sahte ilanlarda logo genellikle olmaz
    has_logo = st.checkbox("Sirket logosu var", value=True)
with col2:
    location = st.text_input("Konum", placeholder="orn: Istanbul, Turkiye")
    # has_questions: Gercek ilanlar genellikle basvuru sorusu icerir
    has_questions = st.checkbox("Basvuru sorulari var", value=False)

# telecommuting: Sahte ilanlarda "evden calis" kalibi sik gorulur
telecommuting = st.checkbox("Uzaktan calisma imkani", value=False)

# Ana metin alani - ilan aciklamasi buraya yapistir
description = st.text_area(
    "Ilan Aciklamasi *",
    height=200,
    placeholder="Is ilaninin tam metnini buraya yapistirin..."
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

# Tahmin Butonu
if st.button("🔎 Analiz Et", type="primary", use_container_width=True):
    # Tum metin alanlarini birlestir - modelin gordugu tam metin
    full_text = f"{title} {location} {description} {requirements} {benefits}"
    if not full_text.strip():
        st.warning("Lutfen en az bir alan doldurun.")
    else:
        pred, prob = predict(
            tfidf, selected_model, full_text,
            int(has_logo), int(has_questions), int(telecommuting)
        )

        st.subheader("Sonuc")

        # Tahmin sonucuna gore uyari veya basari mesaji
        if pred == 1:
            st.error("Bu ilan SAHTE olabilir!")
            confidence = prob[1]  # Sahte olasiligi
        else:
            st.success("Bu ilan GERCEK gorunuyor.")
            confidence = prob[0]  # Gercek olasiligi

        # Guven skoru ve kullanilan model
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Guven Skoru", f"%{confidence*100:.1f}")
        with col_b:
            st.metric("Kullanilan Model", model_name)

        # Her iki sinif icin olasilik degerleri
        st.subheader("Olasilik Dagilimi")
        col_r, col_f = st.columns(2)
        col_r.metric("Gercek Ilan Olasiligi", f"%{prob[0]*100:.1f}")
        col_f.metric("Sahte Ilan Olasiligi",  f"%{prob[1]*100:.1f}")

        # Sahte olma ihtimalini ilerleme cubuguyla goster
        st.progress(float(prob[1]), text="Sahte olma ihtimali")

# Sayfa alti bilgilendirme
st.divider()
st.markdown(
    "<small>EMSCAD veri seti - Ege Universitesi - "
    "Lojistik Regresyon / Random Forest / Naive Bayes</small>",
    unsafe_allow_html=True
)
