"""
Sayfa 1: Yeni Analiz
Kullanici ilan bilgilerini girer, sonuc gosterilir ve gecmise kaydedilir.
"""

import streamlit as st

from src.history_db import add_query, list_queries
from src.model_service import MODEL_FILES, predict
from views.components import reset_analysis, show_result, show_signals

st.title("İlan Analizi")
st.caption(
    "İlan bilgilerini girin. Modeller İngilizce ilanlarla eğitildiği için "
    "metni İngilizce girmelisiniz."
)

# Form: butona basilana kadar sayfa yeniden calismaz
with st.form(f"analysis_form_{st.session_state.get('form_id', 0)}"):
    col1, col2 = st.columns(2)
    title = col1.text_input("İş başlığı", placeholder="Software Engineer")
    location = col2.text_input("Konum", placeholder="US, NY, New York")

    description = st.text_area("İlan açıklaması *", height=180)

    col3, col4 = st.columns(2)
    company_profile = col3.text_area("Şirket profili", height=110)
    requirements = col4.text_area("Gereksinimler", height=110)
    benefits = st.text_area("Yan haklar", height=80)

    # Yapisal ozellikler (evet / hayir)
    # Yatay dizilim: ekran daralirsa yazilar kesilmeden alt satira gecer
    with st.container(horizontal=True):
        has_logo = st.toggle("Şirket logosu var", value=True)
        has_questions = st.toggle("Başvuru soruları var")
        telecommuting = st.toggle("Uzaktan çalışma")

    model_name = st.selectbox("Sınıflandırma modeli", list(MODEL_FILES))
    submitted = st.form_submit_button("Analiz et", type="primary", width="stretch")

if submitted:
    if not description.strip():
        st.warning("İlan açıklaması zorunludur.")
    else:
        # Girilen bilgiler tek bir sozlukte toplanir
        record = {
            "title": title.strip() or "Başlıksız ilan",
            "location": location,
            "company_profile": company_profile,
            "description": description,
            "requirements": requirements,
            "benefits": benefits,
            "has_logo": int(has_logo),
            "has_questions": int(has_questions),
            "telecommuting": int(telecommuting),
            "model_name": model_name,
        }
        with st.spinner("İlan analiz ediliyor..."):
            record["prediction"], record["fake_prob"] = predict(record)

        # Sonucu veritabanina kaydet
        st.session_state["last_id"] = add_query(record)
        # Sol menudeki "son sorgular" listesi guncellensin diye sayfa yenilenir
        st.rerun()

# En son yapilan analizin sonucunu formun altinda goster
last = next((q for q in list_queries() if q["id"] == st.session_state.get("last_id")), None)
if last:
    st.subheader(f"Sonuç: {last['title']}")
    show_result(last)
    show_signals(last)
    # Sonucu kapatip bos forma donmek icin
    if st.button("Yeni analiz yap", width="stretch"):
        reset_analysis()
        st.rerun()
