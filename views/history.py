"""
Sayfa 2: Sorgu Gecmisi
Gecmis sorgular sohbet (chat) gorunumunde listelenir:
kullanicinin gonderdigi ilan bir mesaj, modelin cevabi diger mesajdir.
"""

import streamlit as st

from src.history_db import clear_queries, delete_query, list_queries
from views.components import show_explanation, show_result, show_signals

st.title("Sorgu Geçmişi")

queries = list_queries()

if not queries:
    st.info("Henüz sorgu yok. **Yeni Analiz** sayfasından ilk ilanınızı inceleyin.")
    st.stop()  # Gecmis bossa sayfanin geri kalani calismaz

# Sol menuden bir sorgu secildiyse sadece o gosterilir
selected_id = st.session_state.get("selected_id")
selected = [q for q in queries if q["id"] == selected_id]

if selected:
    if st.button("← Tüm geçmişi göster"):
        del st.session_state["selected_id"]
        st.rerun()
else:
    # Ozet bilgiler
    fake_count = sum(q["prediction"] for q in queries)
    col1, col2, col3 = st.columns(3)
    col1.metric("Toplam sorgu", len(queries), border=True)
    col2.metric("Sahte bulunan", fake_count, border=True)
    col3.metric("Gerçek bulunan", len(queries) - fake_count, border=True)

    # Silme islemi yanlislikla yapilmasin diye onay penceresi icinde
    with st.popover("Geçmişi temizle"):
        st.write("Tüm sorgular kalıcı olarak silinecek.")
        if st.button("Evet, hepsini sil", type="primary"):
            clear_queries()
            st.rerun()

# Her sorgu icin iki sohbet balonu
for q in selected or queries:
    # 1) Kullanicinin gonderdigi ilan
    with st.chat_message("user"):
        st.caption(q["created_at"])
        st.text(q["title"])  # st.text: kullanici metni bicimlendirilmeden yazilir
        with st.expander("İlan detayları"):
            for label, key in [
                ("Konum", "location"),
                ("Açıklama", "description"),
                ("Şirket profili", "company_profile"),
                ("Gereksinimler", "requirements"),
                ("Yan haklar", "benefits"),
            ]:
                if q[key].strip():
                    st.markdown(f"**{label}**")
                    st.text(q[key])

    # 2) Modelin cevabi
    with st.chat_message("assistant"):
        show_result(q)
        show_signals(q)
        # Aciklama yalnizca tek sorgu acikken hesaplanir (tum gecmiste yavaslatir)
        if selected:
            show_explanation(q)
        if st.button("Bu sorguyu sil", key=f"delete_{q['id']}"):
            delete_query(q["id"])
            st.session_state.pop("selected_id", None)
            st.rerun()
