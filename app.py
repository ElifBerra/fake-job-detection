"""
Sahte Is Ilani Tespiti - Web Arayuzu (ana dosya)
Sayfalar views/ klasorundedir, bu dosya sayfa duzenini ve sol menuyu kurar.
Calistirma: python -m streamlit run app.py
"""

import streamlit as st

from src.history_db import list_queries

# Sayfa ayarlari: sekme basligi, ikon ve genislik
st.set_page_config(page_title="İlan Kontrol", page_icon="🛡️", layout="wide")

# Sayfa tanimlari: her biri views/ altinda ayri bir dosya
analysis_page = st.Page("views/analysis.py", title="Yeni Analiz", icon=":material/search:", default=True)
history_page = st.Page("views/history.py", title="Sorgu Geçmişi", icon=":material/forum:")
dataset_page = st.Page("views/dataset.py", title="Veri Seti", icon=":material/table_chart:")

pages = [analysis_page, history_page, dataset_page]
# Hazir menu gizlenir, baglantilar uygulama adinin altina elle eklenir
page = st.navigation(pages, position="hidden")

with st.sidebar:
    st.markdown("### 🛡️ İlan Kontrol")
    st.caption("Sahte iş ilanı tespit sistemi")
    for item in pages:
        st.page_link(item)
    st.divider()

    # Son 8 sorgu, en yenisi ustte
    st.caption("SON SORGULAR")
    recent = list_queries()[::-1][:8]
    if not recent:
        st.caption("Henüz sorgu yok.")
    for q in recent:
        dot = "🔴" if q["prediction"] == 1 else "🟢"
        # Tiklaninca gecmis sayfasinda o sorgu acilir
        if st.button(f"{dot} {q['title'][:28]}", key=f"recent_{q['id']}", width="stretch"):
            st.session_state["selected_id"] = q["id"]
            st.switch_page(history_page)

# Secilen sayfayi calistir
page.run()
