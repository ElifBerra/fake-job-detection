"""
Sayfa 3: Veri Seti
Projede kullanilan EMSCAD veri setini incelemeye yarar:
ozet sayilar, grafikler, filtreleme ve tek ilan detayi.

BU DOSYADA NE VAR: veri asamasi secimi (ham / temiz / dengeli), ozet kutulari ve bes sekme
(Kayitlar, Grafikler, Karsilastirma, Kumeleme, Sutunlar). Kumeleme sekmesi views/cluster_section.py icindedir.
SAYILAR HANGI VERIDEN? Ustteki kutular ve tum sekmeler, secilen asamanin dosyasindan hesaplanir
(ham: 17.880, temiz: 15.562, dengeli: 1.344 ilan). Egitim/test ayrimi bu sayfada yoktur.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from views.charts import grouped_bar, horizontal_bar
from views.cluster_section import show_clusters

# Veri dosyalarinin bulundugu klasor
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Verinin uc asamasi: (dosya adi, aciklama)
STAGES = {
    "Ham veri": (
        "fake_job_postings.csv",
        "Kaggle'dan indirildi\u011fi haliyle, hi\u00e7bir i\u015flem yap\u0131lmam\u0131\u015f veri.",
    ),
    "Temizlenmi\u015f veri": (
        "cleaned_full.csv",
        "HTML kal\u0131nt\u0131lar\u0131 temizlendi, tekrar eden ilanlar ve metin uzunlu\u011fu "
        "a\u015f\u0131r\u0131 k\u0131sa/uzun olanlar (%1 u\u00e7lar) \u00e7\u0131kar\u0131ld\u0131.",
    ),
    "Dengeli veri": (
        "balanced.csv",
        "Undersampling: temiz verideki sahte ilan say\u0131s\u0131 kadar ger\u00e7ek ilan rastgele se\u00e7ildi. "
        "Modeller bu veriyle e\u011fitildi ve test edildi.",
    ),
}


@st.cache_data  # Her dosya bir kez okunup bellekte tutulur
def load_dataset(file_name):
    """Secilen asamanin CSV dosyasini okur ve okunabilir 'sinif' sutunu ekler."""
    # 'text' sutunu diger metinlerin birlesimidir, bellek icin okunmaz
    df = pd.read_csv(DATA_DIR / file_name, usecols=lambda column: column != "text")
    # 0/1 etiketini okunabilir hale getir
    df["sinif"] = df["fraudulent"].map({0: "Ger\u00e7ek", 1: "Sahte"})
    return df


# Sayfa basligi
st.title("Veri Seti")
st.caption("EMSCAD \u00b7 Real / Fake Job Posting Prediction (Kaggle)")

# CSV'ler git'e gonderilmedigi icin baska bilgisayarda olmayabilir
missing_files = [file for file, _ in STAGES.values() if not (DATA_DIR / file).exists()]
if missing_files:
    st.warning(
        f"`data/` klas\u00f6r\u00fcnde eksik dosya var: {', '.join(missing_files)}. "
        "Ham veriyi Kaggle'dan indirin, di\u011ferleri i\u00e7in `python src/_02_cleaning.py` \u00e7al\u0131\u015ft\u0131r\u0131n."
    )
    st.stop()

# Incelenecek asama secimi: asagidaki her sey secilen veriye gore guncellenir
stage = st.radio("Veri a\u015famas\u0131", list(STAGES), horizontal=True)
file_name, explanation = STAGES[stage]
st.info(explanation)
df = load_dataset(file_name)

# --- Ozet kutulari ---
fake_count = int(df["fraudulent"].sum())
col1, col2, col3, col4 = st.columns(4)
col1.metric("Toplam ilan", f"{len(df):,}", border=True)
col2.metric("Ger\u00e7ek", f"{len(df) - fake_count:,}", border=True)
col3.metric("Sahte", f"{fake_count:,}", border=True)
col4.metric("Sahte oran\u0131", f"%{fake_count / len(df) * 100:.1f}", border=True)

# Bes sekme: kayitlar, grafikler, asama karsilastirmasi, kumeleme, sutun aciklamalari
tab_records, tab_charts, tab_compare, tab_clusters, tab_columns = st.tabs(
    ["Kay\u0131tlar", "Grafikler", "Kar\u015f\u0131la\u015ft\u0131rma", "K\u00fcmeleme", "S\u00fctunlar"]
)

with tab_compare:
    # Uc asamadaki ilan sayilari yan yana
    rows = []
    for name, (file, _) in STAGES.items():
        data = load_dataset(file)
        fake = int(data["fraudulent"].sum())
        rows.append({
            "A\u015fama": name,
            "Toplam": len(data),
            "Ger\u00e7ek": len(data) - fake,
            "Sahte": fake,
            "Sahte oran\u0131": f"%{fake / len(data) * 100:.1f}",
        })
    summary = pd.DataFrame(rows)
    st.dataframe(summary, hide_index=True, width="stretch")

    # Ayni sayilarin cubuk grafigi
    st.markdown("**A\u015famalara g\u00f6re ilan say\u0131s\u0131**")
    grouped_bar(summary.set_index("A\u015fama")[["Ger\u00e7ek", "Sahte"]])

    st.caption(
        "Sahte ilan say\u0131s\u0131 temizlikte de azal\u0131r, \u00e7\u00fcnk\u00fc sahte ilanlar\u0131n bir k\u0131sm\u0131 "
        "birbirinin kopyas\u0131d\u0131r."
    )

    # Temizlikte cikarilan ilan sayisi, tablodaki sayilardan hesaplanir
    removed = summary.at[0, "Toplam"] - summary.at[1, "Toplam"]
    # Temiz ve dengeli verideki gercek ilan sayilari
    cleaned_real = summary.at[1, "Ger\u00e7ek"]
    balanced_real = summary.at[2, "Ger\u00e7ek"]
    st.markdown(
        f"**Temizlik:** {removed:,} ilan \u00e7\u0131kar\u0131ld\u0131 (tekrar eden ilanlar ve metin uzunlu\u011fu "
        f"a\u015f\u0131r\u0131 u\u00e7larda olanlar). **Undersampling:** temiz verideki "
        f"{cleaned_real:,} ger\u00e7ek ilandan {balanced_real:,} tanesi rastgele se\u00e7ildi."
    )

# Kumeleme sekmesi: ayrintilar views/cluster_section.py dosyasinda
with tab_clusters:
    show_clusters()

with tab_records:
    # --- Filtreler ---
    col_a, col_b = st.columns([1, 2])
    label = col_a.selectbox("S\u0131n\u0131f", ["T\u00fcm\u00fc", "Ger\u00e7ek", "Sahte"])
    search = col_b.text_input("Ba\u015fl\u0131kta ara", placeholder="\u00f6rn: data entry")

    # view: filtrelerden gecen satirlar
    view = df
    if label != "T\u00fcm\u00fc":
        view = view[view["sinif"] == label]
    if search:
        # regex=False: aranan ifade duz metin olarak islenir
        view = view[view["title"].str.contains(search, case=False, na=False, regex=False)]

    st.caption(f"{len(view):,} ilan bulundu. Detay i\u00e7in sat\u0131r\u0131n solundaki kutuyu i\u015faretleyin.")

    # Tablo: satir secilince altinda ilanin tamami gosterilir
    event = st.dataframe(
        view[["sinif", "title", "location", "employment_type", "industry"]],
        hide_index=True,
        width="stretch",
        # 380 piksel: tablo sayfaya sigsin diye (gorunum).
        height=380,
        on_select="rerun",
        selection_mode="single-row",
        key=f"table_{file_name}",  # asama degisince satir secimi sifirlanir
        column_config={
            "sinif": "S\u0131n\u0131f",
            "title": "Ba\u015fl\u0131k",
            "location": "Konum",
            "employment_type": "\u00c7al\u0131\u015fma tipi",
            "industry": "Sekt\u00f6r",
        },
    )

    # Filtre degisince eski secim tablo disinda kalabilir, bu yuzden kontrol edilir
    selected_rows = [i for i in event.selection.rows if i < len(view)]
    if selected_rows:
        # Secilen ilanin tum alanlari bir kutuda gosterilir
        job = view.iloc[selected_rows[0]]
        with st.container(border=True):
            st.subheader(job["title"])
            st.caption(f"S\u0131n\u0131f: {job['sinif']}")
            for name, key in [
                ("\u015eirket profili", "company_profile"),
                ("A\u00e7\u0131klama", "description"),
                ("Gereksinimler", "requirements"),
                ("Yan haklar", "benefits"),
            ]:
                st.markdown(f"**{name}**")
                st.text(job[key] if pd.notna(job[key]) else "(bo\u015f)")

# Grafikler sekmesi: sinif dagilimi, eksik degerler, yapisal ozellikler
with tab_charts:
    st.markdown("**S\u0131n\u0131f da\u011f\u0131l\u0131m\u0131**")
    horizontal_bar(df["sinif"].value_counts())

    # Eksik deger orani (%) - yalnizca eksigi olan sutunlar
    st.markdown("**S\u00fctunlara g\u00f6re eksik de\u011fer oran\u0131 (%)**")
    missing = (df.isna().mean() * 100).round(1)
    horizontal_bar(missing[missing > 0])

    # Yapisal ozelliklerin sinifa gore orani
    st.markdown("**Yap\u0131sal \u00f6zellikler: s\u0131n\u0131fa g\u00f6re oran (%)**")
    # 0/1 sutunlarin ortalamasi = o ozelligin gorulme orani
    rates = df.groupby("sinif")[["has_company_logo", "has_questions", "telecommuting"]].mean() * 100
    rates.columns = ["Logo var", "Soru var", "Uzaktan"]
    grouped_bar(rates.T.round(1))

# Sutunlar sekmesi: her sutunun ne anlama geldigi
with tab_columns:
    # Sutun adi -> aciklama
    descriptions = {
        "job_id": "\u0130lan numaras\u0131",
        "title": "\u0130\u015f ba\u015fl\u0131\u011f\u0131",
        "location": "Konum",
        "department": "Departman",
        "salary_range": "Maa\u015f aral\u0131\u011f\u0131",
        "company_profile": "\u015eirket tan\u0131t\u0131m\u0131",
        "description": "\u0130lan a\u00e7\u0131klamas\u0131",
        "requirements": "Gereksinimler",
        "benefits": "Yan haklar",
        "telecommuting": "Uzaktan \u00e7al\u0131\u015fma (0/1)",
        "has_company_logo": "\u015eirket logosu var m\u0131 (0/1)",
        "has_questions": "Ba\u015fvuru sorusu var m\u0131 (0/1)",
        "employment_type": "\u00c7al\u0131\u015fma tipi",
        "required_experience": "\u0130stenen deneyim",
        "required_education": "\u0130stenen e\u011fitim",
        "industry": "Sekt\u00f6r",
        "function": "\u0130\u015f alan\u0131",
        "fraudulent": "Hedef de\u011fi\u015fken: 1 = sahte",
    }
    st.dataframe(
        pd.DataFrame({"S\u00fctun": descriptions.keys(), "Anlam\u0131": descriptions.values()}),
        hide_index=True,
        width="stretch",
    )
