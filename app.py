"""
Sahte Is Ilani Tespiti - Web Arayuzu (ana dosya)
Sayfalar views/ klasorundedir, bu dosya sayfa duzenini ve sol menuyu kurar.
Calistirma: python -m streamlit run app.py

BU DOSYADA NE VAR: sayfa ayari, 5 sayfanin tanimi, sol menu (Yeni Analiz dugmesi, baglantilar, son 8 sorgu).
Sayfalarin kendisi views/ klasorundedir.
"""

import streamlit as st

from src.history_db import list_queries
from views.components import reset_analysis

# Sayfa ayarlari: sekme basligi, ikon ve genislik
st.set_page_config(page_title="\u0130lan Kontrol", page_icon="\U0001f6e1\ufe0f", layout="wide")

# Sayfa tanimlari: her biri views/ altinda ayri bir dosya
analysis_page = st.Page("views/analysis.py", title="Yeni Analiz", icon=":material/search:", default=True)
history_page = st.Page("views/history.py", title="Sorgu Ge\u00e7mi\u015fi", icon=":material/forum:")
dataset_page = st.Page("views/dataset.py", title="Veri Seti", icon=":material/table_chart:")
performance_page = st.Page("views/performance.py", title="Model Performans\u0131", icon=":material/monitoring:")
summary_page = st.Page("views/summary.py", title="Proje \u00d6zeti", icon=":material/article:")

# Tum sayfalarin listesi (ilk sayfa varsayilan olarak acilir)
pages = [analysis_page, history_page, dataset_page, performance_page, summary_page]
# Hazir menu gizlenir, baglantilar uygulama adinin altina elle eklenir
page = st.navigation(pages, position="hidden")

# Sol menu: uygulama adi, yeni analiz dugmesi, sayfa baglantilari, son sorgular
with st.sidebar:
    st.markdown("### \U0001f6e1\ufe0f \u0130lan Kontrol")
    st.caption("Sahte i\u015f ilan\u0131 tespit sistemi")
    # "Yeni Analiz" bir dugmedir: her tiklamada bos bir form acar
    if st.button("Yeni Analiz", icon=":material/add:", type="primary", width="stretch"):
        reset_analysis()
        st.switch_page(analysis_page)
    # Diger sayfalara gecis baglantilari
    st.page_link(history_page)
    st.page_link(dataset_page)
    st.page_link(performance_page)
    st.page_link(summary_page)
    st.divider()

    # Son 8 sorgu, en yenisi ustte
    st.caption("SON SORGULAR")
    recent = list_queries()[::-1][:8]
    if not recent:
        st.caption("Hen\u00fcz sorgu yok.")
    for q in recent:
        # Kirmizi nokta: sahte bulundu, yesil nokta: gercek bulundu
        dot = "\U0001f534" if q["prediction"] == 1 else "\U0001f7e2"
        # Tiklaninca gecmis sayfasinda o sorgu acilir
        # [:28]: baslik dugmeye sigsin diye ilk 28 karakter.
        if st.button(f"{dot} {q['title'][:28]}", key=f"recent_{q['id']}", width="stretch"):
            st.session_state["selected_id"] = q["id"]
            st.switch_page(history_page)

# Baska sayfaya gecilince eski analiz sonucu unutulur
if page.title != analysis_page.title:
    st.session_state.pop("last_id", None)

# Secilen sayfayi calistir
page.run()
