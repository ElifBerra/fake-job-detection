"""
Birden fazla sayfada kullanilan ortak arayuz parcalari.
"""

import streamlit as st


def reset_analysis():
    """Analiz sayfasini sifirlar: eski sonuc silinir, form bosaltilir."""
    st.session_state.pop("last_id", None)
    # Form anahtari degisince Streamlit formu bos olarak yeniden olusturur
    st.session_state["form_id"] = st.session_state.get("form_id", 0) + 1


def show_result(record):
    """Tahmin sonucunu kart seklinde gosterir."""
    fake_prob = record["fake_prob"]
    is_fake = record["prediction"] == 1

    # Sonuca gore kirmizi ya da yesil bilgi kutusu
    if is_fake:
        st.error("**Şüpheli ilan:** model bu ilanı SAHTE olarak sınıflandırdı.", icon="⚠️")
    else:
        st.success("**Güvenilir görünüyor:** model bu ilanı GERÇEK olarak sınıflandırdı.", icon="✅")

    # Iki ozet kutusu yan yana
    col1, col2 = st.columns(2)
    col1.metric("Sahte olasılığı", f"%{fake_prob * 100:.1f}", border=True)
    col2.metric("Gerçek olasılığı", f"%{(1 - fake_prob) * 100:.1f}", border=True)

    # Sahte olma ihtimali cubugu
    st.progress(fake_prob, text="Risk seviyesi")
    st.caption(f"Kullanılan model: {record['model_name']}")


def show_signals(record):
    """Ilandaki dikkat ceken yapisal isaretleri listeler (modelden bagimsiz kontrol)."""
    signals = []
    if not record["has_logo"]:
        signals.append("Şirket logosu yok")
    if not record["has_questions"]:
        signals.append("Başvuru sorusu yok")
    if not record["company_profile"].strip():
        signals.append("Şirket profili boş")
    if not record["requirements"].strip():
        signals.append("Gereksinimler belirtilmemiş")

    if signals:
        st.caption("Dikkat edilmesi gereken işaretler: " + " · ".join(signals))
