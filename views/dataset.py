"""
Sayfa 3: Veri Seti
Projede kullanilan EMSCAD veri setini incelemeye yarar:
ozet sayilar, grafikler, filtreleme ve tek ilan detayi.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from views.charts import grouped_bar, horizontal_bar

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FIGURES = Path(__file__).resolve().parent.parent / "outputs" / "figures"

# Verinin uc asamasi: (dosya adi, aciklama)
STAGES = {
    "Ham veri": (
        "fake_job_postings.csv",
        "Kaggle'dan indirildiği haliyle, hiçbir işlem yapılmamış veri.",
    ),
    "Temizlenmiş veri": (
        "cleaned_full.csv",
        "HTML kalıntıları temizlendi, tekrar eden ilanlar ve metin uzunluğu "
        "aşırı kısa/uzun olanlar (%1 uçlar) çıkarıldı.",
    ),
    "Dengeli veri": (
        "balanced.csv",
        "Undersampling: temiz verideki sahte ilan sayısı kadar gerçek ilan rastgele seçildi. "
        "Modeller bu veriyle eğitildi ve test edildi.",
    ),
}


@st.cache_data  # Her dosya bir kez okunup bellekte tutulur
def load_dataset(file_name):
    # 'text' sutunu diger metinlerin birlesimidir, bellek icin okunmaz
    df = pd.read_csv(DATA_DIR / file_name, usecols=lambda column: column != "text")
    # 0/1 etiketini okunabilir hale getir
    df["sinif"] = df["fraudulent"].map({0: "Gerçek", 1: "Sahte"})
    return df


st.title("Veri Seti")
st.caption("EMSCAD · Real / Fake Job Posting Prediction (Kaggle)")

# CSV'ler git'e gonderilmedigi icin baska bilgisayarda olmayabilir
missing_files = [file for file, _ in STAGES.values() if not (DATA_DIR / file).exists()]
if missing_files:
    st.warning(
        f"`data/` klasöründe eksik dosya var: {', '.join(missing_files)}. "
        "Ham veriyi Kaggle'dan indirin, diğerleri için `python src/_02_cleaning.py` çalıştırın."
    )
    st.stop()

# Incelenecek asama secimi: asagidaki her sey secilen veriye gore guncellenir
stage = st.radio("Veri aşaması", list(STAGES), horizontal=True)
file_name, explanation = STAGES[stage]
st.info(explanation)
df = load_dataset(file_name)

# --- Ozet kutulari ---
fake_count = int(df["fraudulent"].sum())
col1, col2, col3, col4 = st.columns(4)
col1.metric("Toplam ilan", f"{len(df):,}", border=True)
col2.metric("Gerçek", f"{len(df) - fake_count:,}", border=True)
col3.metric("Sahte", f"{fake_count:,}", border=True)
col4.metric("Sahte oranı", f"%{fake_count / len(df) * 100:.1f}", border=True)

# Dort sekme: kayitlar, grafikler, asama karsilastirmasi, sutun aciklamalari
tab_records, tab_charts, tab_compare, tab_clusters, tab_columns = st.tabs(
    ["Kayıtlar", "Grafikler", "Karşılaştırma", "Kümeleme", "Sütunlar"]
)

with tab_compare:
    # Uc asamadaki ilan sayilari yan yana
    rows = []
    for name, (file, _) in STAGES.items():
        data = load_dataset(file)
        fake = int(data["fraudulent"].sum())
        rows.append({
            "Aşama": name,
            "Toplam": len(data),
            "Gerçek": len(data) - fake,
            "Sahte": fake,
            "Sahte oranı": f"%{fake / len(data) * 100:.1f}",
        })
    summary = pd.DataFrame(rows)
    st.dataframe(summary, hide_index=True, width="stretch")

    st.markdown("**Aşamalara göre ilan sayısı**")
    grouped_bar(summary.set_index("Aşama")[["Gerçek", "Sahte"]])

    st.caption(
        "Sahte ilan sayısı temizlikte de azalır, çünkü sahte ilanların bir kısmı "
        "birbirinin kopyasıdır."
    )

    # Temizlikte cikarilan ilan sayisi, tablodaki sayilardan hesaplanir
    removed = summary.at[0, "Toplam"] - summary.at[1, "Toplam"]
    st.markdown(
        f"**Temizlik:** {removed:,} ilan çıkarıldı (tekrar eden ilanlar ve metin uzunluğu "
        f"aşırı uçlarda olanlar). **Undersampling:** temiz verideki "
        f"{summary.at[1, 'Gerçek']:,} gerçek ilandan {summary.at[2, 'Gerçek']:,} tanesi rastgele seçildi."
    )

with tab_clusters:
    st.markdown(
        "K-Means, **yalnızca sahte ilanlar** üzerinde çalıştırıldı (4 küme). Amaç sınıflandırma "
        "değil, sahte ilanlarda ortak bir kalıp olup olmadığını keşfetmektir."
    )
    st.image(str(FIGURES / "07_clustering.png"))
    st.image(str(FIGURES / "08_cluster_terms.png"))
    st.markdown(
        """
- **Küme 2, klasik dolandırıcılık dili:** *part time, cash, home, free, from home, experience required*
- **Küme 1, tek sektör:** *oil and gas, aker solutions*. Büyük olasılıkla tek bir şablonun tekrarı
- **Küme 0:** *bonus, recruiting, candidates, your career*. İşe alım ve kariyer dili
- **Küme 3:** *and, to, the, of*. Genel kelimeler baskın, belirgin bir kalıp yok

Not: TF-IDF'te yaygın kelimeler (stop words) çıkarılmadığı için Küme 0 ve 3'te "the, and, to"
görünüyor. Bu bir sınırlılıktır.
"""
    )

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
        key=f"table_{file_name}",  # asama degisince satir secimi sifirlanir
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
    horizontal_bar(df["sinif"].value_counts())

    # Eksik deger orani (%) - yalnizca eksigi olan sutunlar
    st.markdown("**Sütunlara göre eksik değer oranı (%)**")
    missing = (df.isna().mean() * 100).round(1)
    horizontal_bar(missing[missing > 0])

    # Yapisal ozelliklerin sinifa gore orani
    st.markdown("**Yapısal özellikler: sınıfa göre oran (%)**")
    rates = df.groupby("sinif")[["has_company_logo", "has_questions", "telecommuting"]].mean() * 100
    rates.columns = ["Logo var", "Soru var", "Uzaktan"]
    grouped_bar(rates.T.round(1))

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
