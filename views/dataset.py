"""
Sayfa 3: Veri Seti
Projede kullanilan EMSCAD veri setini incelemeye yarar:
ozet sayilar, grafikler, filtreleme ve tek ilan detayi.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "fake_job_postings.csv"


@st.cache_data  # CSV yaklasik 50 MB, bir kez okunup bellekte tutulur
def load_dataset():
    df = pd.read_csv(CSV_PATH)
    # 0/1 etiketini okunabilir hale getir
    df["sinif"] = df["fraudulent"].map({0: "Gerçek", 1: "Sahte"})
    return df


st.title("Veri Seti")
st.caption("EMSCAD · Real / Fake Job Posting Prediction (Kaggle) · Ham veri")

# CSV git'e gonderilmedigi icin baska bilgisayarda olmayabilir
if not CSV_PATH.exists():
    st.warning("`data/fake_job_postings.csv` bulunamadı. Dosyayı Kaggle'dan indirip `data/` klasörüne koyun.")
    st.stop()

df = load_dataset()

# --- Ozet kutulari ---
fake_count = int(df["fraudulent"].sum())
col1, col2, col3, col4 = st.columns(4)
col1.metric("Toplam ilan", f"{len(df):,}", border=True)
col2.metric("Gerçek", f"{len(df) - fake_count:,}", border=True)
col3.metric("Sahte", f"{fake_count:,}", border=True)
col4.metric("Sahte oranı", f"%{fake_count / len(df) * 100:.1f}", border=True)

# Uc sekme: kayitlar, grafikler, sutun aciklamalari
tab_records, tab_charts, tab_columns = st.tabs(["Kayıtlar", "Grafikler", "Sütunlar"])

with tab_records:
    # --- Filtreler ---
    col_a, col_b = st.columns([1, 2])
    label = col_a.selectbox("Sınıf", ["Tümü", "Gerçek", "Sahte"])
    search = col_b.text_input("Başlıkta ara", placeholder="örn: data entry")

    view = df
    if label != "Tümü":
        view = view[view["sinif"] == label]
    if search:
        # regex=False: aranan ifade duz metin olarak islenir
        view = view[view["title"].str.contains(search, case=False, na=False, regex=False)]

    st.caption(f"{len(view):,} ilan bulundu. Detay için satırın solundaki kutuyu işaretleyin.")

    # Tablo: satir secilince altinda ilanin tamami gosterilir
    event = st.dataframe(
        view[["sinif", "title", "location", "employment_type", "industry"]],
        hide_index=True,
        width="stretch",
        height=380,
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "sinif": "Sınıf",
            "title": "Başlık",
            "location": "Konum",
            "employment_type": "Çalışma tipi",
            "industry": "Sektör",
        },
    )

    # Filtre degisince eski secim tablo disinda kalabilir, bu yuzden kontrol edilir
    rows = [i for i in event.selection.rows if i < len(view)]
    if rows:
        job = view.iloc[rows[0]]
        with st.container(border=True):
            st.subheader(job["title"])
            st.caption(f"Sınıf: {job['sinif']}")
            for name, key in [
                ("Şirket profili", "company_profile"),
                ("Açıklama", "description"),
                ("Gereksinimler", "requirements"),
                ("Yan haklar", "benefits"),
            ]:
                st.markdown(f"**{name}**")
                st.text(job[key] if pd.notna(job[key]) else "(boş)")

with tab_charts:
    st.markdown("**Sınıf dağılımı**")
    st.bar_chart(df["sinif"].value_counts(), horizontal=True)

    # Eksik deger orani (%) - yalnizca eksigi olan sutunlar
    st.markdown("**Sütunlara göre eksik değer oranı (%)**")
    missing = (df.isna().mean() * 100).round(1)
    st.bar_chart(missing[missing > 0].sort_values(ascending=False), horizontal=True)

    # Yapisal ozelliklerin sinifa gore orani
    st.markdown("**Yapısal özellikler: sınıfa göre oran (%)**")
    rates = df.groupby("sinif")[["has_company_logo", "has_questions", "telecommuting"]].mean() * 100
    rates.columns = ["Logo var", "Soru var", "Uzaktan"]
    st.bar_chart(rates.T.round(1), stack=False)

with tab_columns:
    # Her sutunun ne anlama geldigi
    descriptions = {
        "job_id": "İlan numarası",
        "title": "İş başlığı",
        "location": "Konum",
        "department": "Departman",
        "salary_range": "Maaş aralığı",
        "company_profile": "Şirket tanıtımı",
        "description": "İlan açıklaması",
        "requirements": "Gereksinimler",
        "benefits": "Yan haklar",
        "telecommuting": "Uzaktan çalışma (0/1)",
        "has_company_logo": "Şirket logosu var mı (0/1)",
        "has_questions": "Başvuru sorusu var mı (0/1)",
        "employment_type": "Çalışma tipi",
        "required_experience": "İstenen deneyim",
        "required_education": "İstenen eğitim",
        "industry": "Sektör",
        "function": "İş alanı",
        "fraudulent": "Hedef değişken: 1 = sahte",
    }
    st.dataframe(
        pd.DataFrame({"Sütun": descriptions.keys(), "Anlamı": descriptions.values()}),
        hide_index=True,
        width="stretch",
    )
