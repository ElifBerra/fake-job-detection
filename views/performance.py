"""
Sayfa 4: Model Performansi
Modellerin test sonuclarini, veri sizintisi kontrollerini, esik analizini
ve hata orneklerini gosterir. Sayilar src/_07_evaluation.py tarafindan uretilir.

BU DOSYADA NE VAR: F1 ozeti, egitim-test karsilastirmasi (src/_05_modeling.py sonucu), uc test sekmesi (tablo + karisiklik matrisi), karar esigi analizi,
hata ornekleri, veri sizintisi kontrolleri ve yorum metni. Tum sayilar src/_07_evaluation.py sonuc dosyalarindan okunur.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from views.charts import grouped_bar, lines

# Sonuc dosyalarinin bulundugu klasor
OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
# Uc test senaryosunun adlari (sonuc tablosundaki "Senaryo" sutunuyla ayni)
BALANCED, REALISTIC, UNIQUE = "Dengeli test", "Ger\u00e7ek da\u011f\u0131l\u0131m testi", "Benzersiz ilan testi"
# Her senaryonun sekme altindaki kisa aciklamasi
SCENARIO_TEXT = {
    BALANCED: "Test setinde sahte ve ger\u00e7ek ilan say\u0131s\u0131 neredeyse e\u015fit. Ger\u00e7ek ilanlar undersampling ile se\u00e7ildi.",
    REALISTIC: "Sahte ilanlar ayn\u0131, ger\u00e7ek ilanlar temiz verideki orana g\u00f6re \u00e7o\u011falt\u0131ld\u0131. Test setine undersampling uygulanmad\u0131.",
    UNIQUE: "Ger\u00e7ek da\u011f\u0131l\u0131m testinden, e\u011fitimdeki bir ilana %90 ve \u00fczeri benzeyen ilanlar \u00e7\u0131kar\u0131ld\u0131. En sert test budur.",
}

# Sayfa basligi
st.title("Model Performans\u0131")
st.caption("Ayn\u0131 e\u011fitilmi\u015f modeller \u00fc\u00e7 farkl\u0131 test setinde \u00f6l\u00e7\u00fcld\u00fc.")

# Sonuc dosyalari yoksa uyari verip sayfayi durdur
if not (OUT_DIR / "evaluation_results.csv").exists() or not (OUT_DIR / "evaluation_info.json").exists():
    st.warning("Sonu\u00e7 dosyalar\u0131 yok. \u00d6nce `python -m src._07_evaluation` \u00e7al\u0131\u015ft\u0131r\u0131n.")
    st.stop()

# results: metrik tablosu, info: kontroller + esik analizi + hata ornekleri
results = pd.read_csv(OUT_DIR / "evaluation_results.csv")
info = json.loads((OUT_DIR / "evaluation_info.json").read_text(encoding="utf-8"))
checks = info["checks"]

# --- 1) Ozet: uc testte F1 ---
st.subheader("Kar\u015f\u0131la\u015ft\u0131rma \u00f6zeti")
# Satir: model, sutun: senaryo, deger: F1
f1 = results.pivot(index="Model", columns="Senaryo", values="F1")[[BALANCED, REALISTIC, UNIQUE]]
st.dataframe(f1.reset_index().rename_axis(columns=None), hide_index=True, width="stretch")
# Yatay eksen test senaryolari (mantikli sirayla), renkler modeller
grouped_bar(f1.T)
st.caption("F1 skoru. Testler sa\u011fa do\u011fru zorla\u015f\u0131r: dengeli \u2192 ger\u00e7ek da\u011f\u0131l\u0131m \u2192 benzersiz ilanlar.")

# --- Egitim seti sonuclari ve test ile karsilastirma ---
# Dosya src/_05_modeling.py tarafindan uretilir; yoksa bu bolum atlanir
if (OUT_DIR / "train_test_results.csv").exists():
    # Kaydedilmis tablo okunur; her satir bir modelin egitim ya da test sonucudur
    train_test = pd.read_csv(OUT_DIR / "train_test_results.csv")
    train_rows = train_test[train_test["Set"] == "Egitim"]
    metric_columns = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]

    # Modellerin ogrendigi 1075 ilan uzerindeki metrikler
    st.subheader("E\u011fitim seti sonu\u00e7lar\u0131")
    st.caption(
        "Modellerin \u00f6\u011frendi\u011fi e\u011fitim setinde hesaplanan metrikler. Model bu ilanlar\u0131 daha \u00f6nce g\u00f6rd\u00fc\u011f\u00fc i\u00e7in "
        "ger\u00e7ek ba\u015far\u0131 test sonu\u00e7lar\u0131ndan okunur."
    )
    st.dataframe(train_rows[["Model"] + metric_columns], hide_index=True, width="stretch")

    # Egitim setinin karisiklik matrisleri: satir = gercek durum, sutun = modelin dedigi
    st.markdown("**Kar\u0131\u015f\u0131kl\u0131k matrisleri (e\u011fitim seti)**")
    for column, (_, row) in zip(st.columns(3), train_rows.iterrows()):
        matrix = pd.DataFrame(
            [[row["TN"], row["FP"]], [row["FN"], row["TP"]]],
            index=["Ger\u00e7ek ilan", "Sahte ilan"],
            columns=["Ger\u00e7ek dendi", "Sahte dendi"],
        )
        column.caption(row["Model"])
        column.dataframe(matrix, width="stretch")

    # Ayni modelin egitim ve dengeli test sonuclari alt alta
    st.subheader("E\u011fitim ve test kar\u015f\u0131la\u015ft\u0131rmas\u0131")
    st.caption("E\u011fitim skoru testten \u00e7ok y\u00fcksekse model ezberlemi\u015ftir (a\u015f\u0131r\u0131 \u00f6\u011frenme).")
    # 'Egitim' ekranda Turkce harflerle gosterilir
    train_test["Set"] = train_test["Set"].replace({"Egitim": "E\u011fitim"})
    st.dataframe(train_test[["Model", "Set"] + metric_columns], hide_index=True, width="stretch")
    # Her model icin egitim F1 - test F1 farki
    f1_by_set = train_test.pivot(index="Model", columns="Set", values="F1")
    gaps = f1_by_set["E\u011fitim"] - f1_by_set["Test"]
    st.caption("F1 fark\u0131 (e\u011fitim - test): " + " \u00b7 ".join(f"{name}: {gap:.3f}" for name, gap in gaps.items()))

# --- 2) Her senaryo: tablo + karisiklik matrisleri ---
st.subheader("Ayr\u0131nt\u0131l\u0131 sonu\u00e7lar")
# Her senaryo icin bir sekme
tabs = st.tabs([BALANCED, REALISTIC, UNIQUE])
for tab, scenario in zip(tabs, [BALANCED, REALISTIC, UNIQUE]):
    with tab:
        st.caption(SCENARIO_TEXT[scenario])
        # Senaryonun metrik tablosu (yardimci sutunlar gizlenir)
        table =results[results["Senaryo"] == scenario].drop(columns=["Senaryo", "Do\u011fru ger\u00e7ek"])
        st.dataframe(table, hide_index=True, width="stretch")

        # Karisiklik matrisi: satir = gercek durum, sutun = modelin dedigi
        st.markdown("**Kar\u0131\u015f\u0131kl\u0131k matrisleri**")
        # Uc model yan yana: her biri icin 2x2 matris
        columns = st.columns(3)
        for column, (_, row) in zip(columns, results[results["Senaryo"] == scenario].iterrows()):
            matrix = pd.DataFrame(
                [[row["Do\u011fru ger\u00e7ek"], row["Yanl\u0131\u015f alarm"]], [row["Ka\u00e7an sahte"], row["Yakalanan sahte"]]],
                index=["Ger\u00e7ek ilan", "Sahte ilan"],
                columns=["Ger\u00e7ek dendi", "Sahte dendi"],
            )
            column.caption(row["Model"])
            column.dataframe(matrix, width="stretch")

# --- 3) Esik analizi ---
st.subheader("Karar e\u015fi\u011fi analizi")
st.caption(
    "Model her ilana bir sahte olas\u0131l\u0131\u011f\u0131 verir. E\u015fik, bu olas\u0131l\u0131\u011f\u0131n ka\u00e7tan sonra "
    "'sahte' say\u0131laca\u011f\u0131n\u0131 belirler. Varsay\u0131lan 0,5'tir. Ger\u00e7ek da\u011f\u0131l\u0131m testi \u00fczerinde g\u00f6sterilir."
)
model_choice = st.selectbox("Model", list(info["thresholds"]), key="threshold_model")
# Secilen modelin esik tablosu: indeks = esik degeri
curve = pd.DataFrame(info["thresholds"][model_choice]).set_index("threshold")
# Cizgi grafik: esik arttikca precision / recall / F1 nasil degisir
lines(curve[["precision", "recall", "f1"]], "Karar e\u015fi\u011fi")
# Ayni degerlerin tablosu (basliklar Turkcelestirilir)
st.dataframe(
    curve.reset_index().rename(columns={
        "threshold": "E\u015fik", "precision": "Precision", "recall": "Recall", "f1": "F1",
        "false_alarms": "Yanl\u0131\u015f alarm", "missed_fakes": "Ka\u00e7an sahte",
    }),
    hide_index=True, width="stretch",
)
st.caption(
    "E\u015fik y\u00fckseldik\u00e7e yanl\u0131\u015f alarm azal\u0131r ama ka\u00e7an sahte ilan artar. "
    "Hangisinin daha maliyetli oldu\u011funa uygulama amac\u0131 karar verir."
)

# --- 4) Hata ornekleri ---
st.subheader("Hata \u00f6rnekleri (Random Forest, ger\u00e7ek da\u011f\u0131l\u0131m testi)")
# Sol sutun: yanlis alarmlar, sag sutun: kacan sahteler (her biri en kotu 3 ornek)
col_fp, col_fn = st.columns(2)
for column, key, heading in [
    (col_fp, "false_positives", "Yanl\u0131\u015f alarm: ger\u00e7ek ilana 'sahte' dendi"),
    (col_fn, "false_negatives", "Ka\u00e7an sahte: sahte ilana 'ger\u00e7ek' dendi"),
]:
    column.markdown(f"**{heading}**")
    for example in info["errors"][key]:
        with column.container(border=True):
            st.markdown(f"{example['title']}  \nSahte olas\u0131l\u0131\u011f\u0131: %{example['prob'] * 100:.0f}")
            st.caption(example["snippet"] + "...")

# --- 5) Guvenilirlik kontrolleri ---
st.subheader("Veri s\u0131z\u0131nt\u0131s\u0131 ve g\u00fcvenilirlik kontrolleri")
sizes = checks["sizes"]
st.markdown(
    f"**Veri ak\u0131\u015f\u0131:** {sizes['raw']:,} ham ilan \u2192 {sizes['cleaned']:,} temiz ilan \u2192 "
    f"{sizes['balanced']:,} dengeli ilan \u2192 {checks['train_size']:,} e\u011fitim"
)
# Kontrol tablosu satirlari: (kontrol, sonuc, sorun yok mu?)
# '< 10': gercek ilanlarda yakin kopya orani %10'un altindaysa sorun yok sayilir (elle secilen sinir).
# Sahte ilanlarda oran %30.6 oldugu icin satir uyari (!) gosterir; bu sablonla uretilen sahte ilanlarin dogasidir, kod hatasi degildir.
rows = [
    ("E\u011fitim ve testte ayn\u0131 ilan numaras\u0131", f"{checks['id_overlap']} ilan", checks["id_overlap"] == 0),
    ("E\u011fitim ve testte birebir ayn\u0131 metin", f"{checks['text_overlap']} ilan", checks["text_overlap"] == 0),
    ("TF-IDF yaln\u0131zca e\u011fitim metninden \u00f6\u011frenildi", "Evet" if checks["tfidf_fit_on_train_only"] else "Hay\u0131r",
     checks["tfidf_fit_on_train_only"]),
    ("Dengeli teste undersampling uyguland\u0131", "Evet (ger\u00e7ek ilanlar se\u00e7ilerek)", True),
    ("Ger\u00e7ek da\u011f\u0131l\u0131m testine undersampling uyguland\u0131", "Hay\u0131r", True),
    (f"Testte e\u011fitimdekine %{checks['similarity_limit'] * 100:.0f}+ benzeyen sahte ilan",
     f"%{checks['near_duplicate_fake_pct']}", False),
    (f"Testte e\u011fitimdekine %{checks['similarity_limit'] * 100:.0f}+ benzeyen ger\u00e7ek ilan",
     f"%{checks['near_duplicate_real_pct']}", checks["near_duplicate_real_pct"] < 10),
]
checks_table = pd.DataFrame(rows, columns=["Kontrol", "Sonu\u00e7", "Sorun yok"])
# True / False degerleri isaretlere cevrilir
checks_table["Sorun yok"] = checks_table["Sorun yok"].map({True: "\u2705", False: "\u26a0\ufe0f"})
st.dataframe(checks_table, hide_index=True, width="stretch")
# Yakin kopya orani yuksek oldugu icin uyari kutusu
st.warning(
    f"Sahte ilanlar \u015fablonla \u00fcretildi\u011fi i\u00e7in test sahtelerinin %{checks['near_duplicate_fake_pct']}'i "
    "e\u011fitimdeki bir ilan\u0131n neredeyse kopyas\u0131. Bu, sonu\u00e7lar\u0131 iyimser g\u00f6sterebilir. "
    "Bu y\u00fczden 'Benzersiz ilan testi' de raporland\u0131."
)

# --- 6) Yorum: sayilar tablodan okunur ---
st.subheader("Sonu\u00e7lar nas\u0131l okunmal\u0131?")
# Random Forest satirlari, senaryo adina gore: rf.at[senaryo, metrik]
rf = results[results["Model"] == "Random Forest"].set_index("Senaryo")
# Yanlis alarm sayilari: dengeli testte ve gercek dagilim testinde
false_alarm_balanced = rf.at[BALANCED, "Yanl\u0131\u015f alarm"]
false_alarm_realistic = rf.at[REALISTIC, "Yanl\u0131\u015f alarm"]
# Metindeki sayilar tablodan gelir, boylece yorum hep guncel kalir
st.markdown(
    f"""
- **Dengeli testte** Random Forest F1 = {rf.at[BALANCED, 'F1']:.2f}. Bu, iki s\u0131n\u0131f\u0131n e\u015fit oldu\u011fu yapay bir ortamd\u0131r.
- **Ger\u00e7ek da\u011f\u0131l\u0131mda** sahtelerin %{rf.at[REALISTIC, 'Recall'] * 100:.0f}'\u0131 yakalan\u0131yor (recall) ama
  precision {rf.at[BALANCED, 'Precision']:.2f} \u2192 {rf.at[REALISTIC, 'Precision']:.2f} d\u00fc\u015f\u00fcyor:
  yanl\u0131\u015f alarm {false_alarm_balanced} \u2192 {false_alarm_realistic}.
- **Benzersiz ilanlarda** recall {rf.at[UNIQUE, 'Recall']:.2f}, precision {rf.at[UNIQUE, 'Precision']:.2f}:
  yeni tip sahte ilanlarda performans daha d\u00fc\u015f\u00fck.
- **ROC-AUC** s\u0131n\u0131f oran\u0131ndan az etkilenir, bu y\u00fczden iyimser g\u00f6r\u00fcn\u00fcr. **PR-AUC** nadir s\u0131n\u0131f
  (sahte ilan) i\u00e7in daha d\u00fcr\u00fcst bir \u00f6l\u00e7\u00fctt\u00fcr: Random Forest i\u00e7in {rf.at[BALANCED, 'PR-AUC']:.2f} \u2192
  {rf.at[REALISTIC, 'PR-AUC']:.2f}.
- Sonu\u00e7: sistem tek ba\u015f\u0131na karar vermek i\u00e7in de\u011fil, \u015f\u00fcpheli ilanlar\u0131 **incelemeye ay\u0131rmak** i\u00e7in uygundur.
"""
)

# Metriklerin kisa sozlugu (acilir kutu)
with st.expander("\u00d6l\u00e7\u00fctler ne anlama geliyor?"):
    st.markdown(
        """
- **Accuracy:** t\u00fcm tahminlerin do\u011fru olma oran\u0131. Dengesiz veride yan\u0131lt\u0131c\u0131d\u0131r.
- **Precision:** "sahte" dediklerimizin ger\u00e7ekten sahte olma oran\u0131
- **Recall:** sahte ilanlar\u0131n yakalanma oran\u0131
- **F1:** precision ve recall'un harmonik ortalamas\u0131
- **ROC-AUC:** modelin iki s\u0131n\u0131f\u0131 ay\u0131rma g\u00fcc\u00fc (1.0 en iyi)
- **PR-AUC:** precision-recall e\u011frisinin alt\u0131ndaki alan; nadir s\u0131n\u0131fta daha duyarl\u0131 \u00f6l\u00e7\u00fct
- **Yanl\u0131\u015f alarm:** ger\u00e7ek oldu\u011fu halde sahte denen ilan say\u0131s\u0131
"""
    )
