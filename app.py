"""
Streamlit Web Arayüzü — Sahte İş İlanı Tespiti
Kullanıcı bir iş ilanı metnini girer, seçilen model
ilanın sahte mi gerçek mi olduğunu tahmin eder.
Çalıştırma: python -m streamlit run app.py
"""

import streamlit as st
import joblib
import numpy as np
from scipy.sparse import hstack, csr_matrix
import re
from bs4 import BeautifulSoup

# ── Sayfa Ayarları ───────────────────────────────────────────────
st.set_page_config(
    page_title="Sahte İş İlanı Tespiti",
    page_icon="🔍",
    layout="centered"
)

# ── Model Yükleme ────────────────────────────────────────────────
@st.cache_resource  # Modelleri bir kez yükle, her istekte yeniden yükleme
def load_models():
    """Eğitilmiş TF-IDF ve üç sınıflandırma modelini yükler."""
    tfidf = joblib.load("outputs/models/tfidf.pkl")
    lr    = joblib.load("outputs/models/lojistik_regresyon.pkl")
    rf    = joblib.load("outputs/models/random_forest.pkl")
    nb    = joblib.load("outputs/models/naive_bayes.pkl")
    return tfidf, {"Lojistik Regresyon": lr, "Random Forest": rf, "Naive Bayes": nb}

def clean_text(text):
    """Kullanıcının girdiği metni HTML ve fazla boşluklardan temizler."""
    if not text:
        return ""
    soup = BeautifulSoup(str(text), "lxml")
    clean = soup.get_text(separator=" ")
    return re.sub(r'\s+', ' ', clean).strip()

def predict(tfidf, model, text, has_logo, has_questions, telecommuting):
    """
    Girilen metni TF-IDF ile vektörleştirir,
    yapısal özelliklerle birleştirir ve tahmin üretir.
    """
    cleaned = clean_text(text)
    # Metni TF-IDF matrisine dönüştür (eğitimdeki kelime dağarcığı kullanılır)
    X_tfidf = tfidf.transform([cleaned])
    # Yapısal özellikleri seyrek matrise çevir
    X_struct = csr_matrix([[telecommuting, has_logo, has_questions]])
    # TF-IDF + yapısal özellikleri yan yana birleştir
    X = hstack([X_tfidf, X_struct])
    pred = model.predict(X)[0]           # 0 veya 1
    prob = model.predict_proba(X)[0]     # [gerçek olasılığı, sahte olasılığı]
    return pred, prob

# ── Arayüz ───────────────────────────────────────────────────────
st.title("🔍 Sahte İş İlanı Tespiti")
st.markdown("İlan bilgilerini girin, model gerçek mi sahte mi olduğunu tahmin etsin.")
st.divider()

# Modelleri yükle
tfidf, models = load_models()

# Kullanıcı model seçer — varsayılan: Random Forest (en iyi F1 skoru)
model_name = st.selectbox("Model Seç", list(models.keys()), index=1)
selected_model = models[model_name]

st.subheader("İlan Bilgileri")

# İki sütunlu düzen: sol = metin alanları, sağ = kutucuklar
col1, col2 = st.columns(2)
with col1:
    title = st.text_input("İş Başlığı", placeholder="örn: Software Engineer")
    # has_company_logo: Sahte ilanlarda logo genellikle olmaz
    has_logo = st.checkbox("Şirket logosu var", value=True)
with col2:
    location = st.text_input("Konum", placeholder="örn: İstanbul, Türkiye")
    # has_questions: Gerçek ilanlar genellikle başvuru sorusu içerir
    has_questions = st.checkbox("Başvuru soruları var", value=False)

# telecommuting: Sahte ilanlarda "evden çalış" kalıbı sık görülür
telecommuting = st.checkbox("Uzaktan çalışma imkânı", value=False)

# Ana metin alanı — ilan açıklaması buraya yapıştırılır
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

# ── Tahmin Butonu ─────────────────────────────────────────────────
if st.button("🔎 Analiz Et", type="primary", use_container_width=True):
    # Tüm metin alanlarını birleştir — modelin gördüğü tam metin
    full_text = f"{title} {location} {description} {requirements} {benefits}"
    if not full_text.strip():
        st.warning("Lütfen en az bir alan doldurun.")
    else:
        pred, prob = predict(
            tfidf, selected_model, full_text,
            int(has_logo), int(has_questions), int(telecommuting)
        )

        st.subheader("Sonuç")

        # Tahmin sonucuna göre uyarı veya başarı mesajı
        if pred == 1:
            st.error("⚠️ Bu ilan **SAHTE** olabilir!")
            confidence = prob[1]  # Sahte olasılığı
        else:
            st.success("✅ Bu ilan **GERÇEK** görünüyor.")
            confidence = prob[0]  # Gerçek olasılığı

        # Güven skoru ve kullanılan model
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Güven Skoru", f"%{confidence*100:.1f}")
        with col_b:
            st.metric("Kullanılan Model", model_name)

        # Her iki sınıf için olasılık değerleri
        st.subheader("Olasılık Dağılımı")
        col_r, col_f = st.columns(2)
        col_r.metric("Gerçek İlan Olasılığı", f"%{prob[0]*100:.1f}")
        col_f.metric("Sahte İlan Olasılığı",  f"%{prob[1]*100:.1f}")

        # Sahte olma ihtimalini ilerleme çubuğuyla göster
        st.progress(float(prob[1]), text="Sahte olma ihtimali")

# Sayfa altı bilgilendirme
st.divider()
st.markdown(
    "<small>EMSCAD veri seti · Ege Üniversitesi · "
    "Lojistik Regresyon / Random Forest / Naive Bayes</small>",
    unsafe_allow_html=True
)
