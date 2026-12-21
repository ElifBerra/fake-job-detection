"""
Sayfa 5: Proje Ozeti
Yontem, tasarim kararlari ve sonuclarin tek sayfada ozeti.
Her karar icin kanitin gosterildigi sayfaya baglanti vardir.
Sayilar sonuc dosyalarindan okunur, boylece sayfa guncel kalir.

BU DOSYADA NE VAR: amac, yontem tablosu, 6 tasarim karari (her birinin kanit sayfasina baglantisi), sonuc ozeti, sinirliliklar.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

# Sonuc dosyalarinin bulundugu klasor
OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

# Sayfa basligi
st.title("Proje \u00d6zeti")
st.caption("Y\u00f6ntem, tasar\u0131m kararlar\u0131 ve sonu\u00e7lar. Her karar\u0131n kan\u0131t\u0131 ilgili sayfada.")

if not (OUT_DIR / "evaluation_results.csv").exists() or not (OUT_DIR / "evaluation_info.json").exists():
    st.warning("Sonu\u00e7 dosyalar\u0131 yok. \u00d6nce `python -m src._07_evaluation` \u00e7al\u0131\u015ft\u0131r\u0131n.")
    st.stop()

# Test sonuclari (tablo) ve kontroller / esik analizi (json) dosyalardan okunur
results = pd.read_csv(OUT_DIR / "evaluation_results.csv")
info = json.loads((OUT_DIR / "evaluation_info.json").read_text(encoding="utf-8"))
checks = info["checks"]
# Veri asamalarindaki ilan sayilari: ham, temiz, dengeli
sizes = checks["sizes"]


def row(model, scenario):
    """Bir modelin bir testteki sonuc satiri."""
    return results[(results["Model"] == model) & (results["Senaryo"] == scenario)].iloc[0]


# Metinlerde kullanilan sayilar: Random Forest'in gercek dagilim ve benzersiz ilan sonuclari
rf_real = row("Random Forest", "Ger\u00e7ek da\u011f\u0131l\u0131m testi")
rf_uni = row("Random Forest", "Benzersiz ilan testi")
# Random Forest icin F1'i en yuksek olan karar esigi
best_threshold = max(info["thresholds"]["Random Forest"], key=lambda r: r["f1"])

# --- 1) Amac ve veri ---
st.subheader("Ama\u00e7 ve veri")
st.markdown(
    f"""
Sahte i\u015f ilanlar\u0131n\u0131 metinlerinden ve yap\u0131sal \u00f6zelliklerinden (logo, ba\u015fvuru sorusu, uzaktan \u00e7al\u0131\u015fma)
otomatik tespit eden bir sistem. Veri: **EMSCAD**, Ege \u00dcniversitesi, {sizes['raw']:,} etiketli ilan
(2012-2014, Workable). \u0130lanlar\u0131n yakla\u015f\u0131k %5'i sahte.
"""
)
st.page_link("views/dataset.py", label="Veriyi incele: Veri Seti sayfas\u0131", icon=":material/table_chart:")

# --- 2) Yontem adimlari ---
st.subheader("Y\u00f6ntem")
# Yontem adimlari tablosu: adim no, asama, ne yapildi
st.dataframe(
    pd.DataFrame(
        [
            ("1", "Veri temizleme", f"HTML temizli\u011fi, tekrarlar\u0131n ve u\u00e7 uzunluklar\u0131n \u00e7\u0131kar\u0131lmas\u0131: {sizes['raw']:,} \u2192 {sizes['cleaned']:,} ilan"),
            ("2", "Dengeleme", f"Undersampling: sahte say\u0131s\u0131 kadar ger\u00e7ek ilan se\u00e7ildi \u2192 {sizes['balanced']:,} ilan"),
            ("3", "B\u00f6lme", f"%80 e\u011fitim ({checks['train_size']:,}), %20 test. TF-IDF yaln\u0131zca e\u011fitimden \u00f6\u011frenilir"),
            ("4", "\u00d6zellikler", "TF-IDF (5.000 kelime ve kelime \u00e7ifti) + 3 yap\u0131sal \u00f6zellik = 5.003 s\u00fctun"),
            ("5", "Modeller", "Lojistik Regresyon, Random Forest, Naive Bayes"),
            ("6", "De\u011ferlendirme", "\u00dc\u00e7 test: dengeli, ger\u00e7ek da\u011f\u0131l\u0131m, benzersiz ilanlar"),
            ("7", "K\u00fcmeleme", "Sahte ilanlarda K-Means (4 k\u00fcme)"),
        ],
        columns=["Ad\u0131m", "A\u015fama", "Ne yap\u0131ld\u0131"],
    ),
    hide_index=True,
    width="stretch",
)

# --- 3) Tasarim kararlari ve kanitlari ---
st.subheader("Tasar\u0131m kararlar\u0131 ve kan\u0131tlar\u0131")
# Her karar bir kutuda: baslik, aciklama, kanitin oldugu sayfaya baglanti

# Karar 1: dengesiz veri
with st.container(border=True):
    st.markdown("**Dengesiz veri: undersampling**")
    st.markdown(
        "Sahte ilan \u00e7ok az oldu\u011fu i\u00e7in s\u0131n\u0131flar e\u015fitlendi. Bedeli: "
        f"{sizes['cleaned'] - sizes['balanced']:,} ilan e\u011fitime girmedi. Test iki \u015fekilde yap\u0131ld\u0131: "
        "dengeli (yapay) ve ger\u00e7ek da\u011f\u0131l\u0131m (undersampling uygulanmadan)."
    )
    st.page_link("views/dataset.py", label="Kan\u0131t: Veri Seti \u2192 Kar\u015f\u0131la\u015ft\u0131rma sekmesi", icon=":material/arrow_forward:")

# Karar 2: veri sizintisi
with st.container(border=True):
    st.markdown("**Veri s\u0131z\u0131nt\u0131s\u0131 \u00f6nlemi**")
    st.markdown(
        f"\u00d6nce b\u00f6l\u00fcn\u00fcr, sonra TF-IDF yaln\u0131zca e\u011fitim metninden \u00f6\u011frenilir. E\u011fitim ve testte ayn\u0131 ilan: "
        f"{checks['id_overlap']}. Testteki sahte ilanlar\u0131n %{checks['near_duplicate_fake_pct']}'i e\u011fitimdekine "
        "benzedi\u011fi i\u00e7in ayr\u0131ca benzersiz ilanlarla test edildi."
    )
    st.page_link("views/performance.py", label="Kan\u0131t: Model Performans\u0131 \u2192 G\u00fcvenilirlik kontrolleri", icon=":material/arrow_forward:")

# Karar 3: olcut secimi
with st.container(border=True):
    st.markdown("**\u00d6l\u00e7\u00fct se\u00e7imi: accuracy yerine precision, recall, F1, PR-AUC**")
    st.markdown(
        f"Ger\u00e7ek da\u011f\u0131l\u0131mda Random Forest accuracy {rf_real['Accuracy']:.2f} g\u00f6r\u00fcn\u00fcr ama precision "
        f"{rf_real['Precision']:.2f}. Sahte ilan nadir oldu\u011fu i\u00e7in accuracy yan\u0131lt\u0131c\u0131d\u0131r."
    )
    st.page_link("views/performance.py", label="Kan\u0131t: Model Performans\u0131 \u2192 Kar\u0131\u015f\u0131kl\u0131k matrisleri", icon=":material/arrow_forward:")

# Karar 4: karar esigi (0,5 esigindeki yanlis alarm ve kacan sahte sayilari)
default_false_alarms = int(rf_real["Yanl\u0131\u015f alarm"])
default_missed = int(rf_real["Ka\u00e7an sahte"])
with st.container(border=True):
    st.markdown("**Karar e\u015fi\u011fi**")
    st.markdown(
        f"Varsay\u0131lan e\u015fik 0,5'te Random Forest F1 = {rf_real['F1']:.2f}. E\u015fik "
        f"{best_threshold['threshold']} yap\u0131l\u0131nca F1 = {best_threshold['f1']:.2f}: yanl\u0131\u015f alarm "
        f"{default_false_alarms} \u2192 {best_threshold['false_alarms']}, ka\u00e7an sahte "
        f"{default_missed} \u2192 {best_threshold['missed_fakes']}."
    )
    st.markdown("Yeni Analiz sayfas\u0131nda e\u015fik ayarlanabilir (varsay\u0131lan 0,5); uygulama amac\u0131na g\u00f6re se\u00e7ilir.")
    st.page_link("views/performance.py", label="Kan\u0131t: Model Performans\u0131 \u2192 Karar e\u015fi\u011fi analizi", icon=":material/arrow_forward:")

# Karar 5: aciklanabilirlik
with st.container(border=True):
    st.markdown("**A\u00e7\u0131klanabilirlik**")
    st.markdown(
        "Her ilan i\u00e7in, hangi kelime ve \u00f6zelli\u011fin karar\u0131 sahte ya da ger\u00e7ek y\u00f6n\u00fcne itti\u011fi g\u00f6sterilir "
        "(her \u00f6geyi tek tek \u00e7\u0131kar\u0131p olas\u0131l\u0131\u011f\u0131n de\u011fi\u015fimine bak\u0131l\u0131r)."
    )
    st.page_link("views/analysis.py", label="Kan\u0131t: Yeni Analiz \u2192 haz\u0131r \u00f6rnekle analiz", icon=":material/arrow_forward:")

# Karar 6: kumeleme
with st.container(border=True):
    st.markdown("**K\u00fcmeleme**")
    st.markdown(
        "Sahte ilanlar rastgele de\u011fil, tekrar eden kal\u0131plarla yaz\u0131l\u0131yor: doland\u0131r\u0131c\u0131l\u0131k dili "
        "(*part time, cash, home, free*) ve tek sekt\u00f6re ait \u015fablonlar (petrol ve gaz)."
    )
    st.page_link("views/dataset.py", label="Kan\u0131t: Veri Seti \u2192 K\u00fcmeleme sekmesi", icon=":material/arrow_forward:")

# --- 4) Sonuc ozeti ---
st.subheader("Sonu\u00e7 \u00f6zeti")
# Gercek dagilim testinin tablosu: her modelin yakaladigi, kacirdigi ve metrikleri
summary =results[results["Senaryo"] == "Ger\u00e7ek da\u011f\u0131l\u0131m testi"][
    ["Model", "Yakalanan sahte", "Ka\u00e7an sahte", "Yanl\u0131\u015f alarm", "Precision", "Recall", "F1", "PR-AUC"]
]
st.caption("Ger\u00e7ek da\u011f\u0131l\u0131m testi (varsay\u0131lan e\u015fik 0,5)")
st.dataframe(summary, hide_index=True, width="stretch")
st.markdown(
    f"""
- Modeller sahte ilanlar\u0131n b\u00fcy\u00fck k\u0131sm\u0131n\u0131 yakal\u0131yor (Random Forest recall {rf_real['Recall']:.2f}),
  ama ger\u00e7ek da\u011f\u0131l\u0131mda yanl\u0131\u015f alarm say\u0131s\u0131 y\u00fcksek (precision {rf_real['Precision']:.2f}).
- E\u011fitimdekine benzemeyen yeni sahte ilanlarda recall {rf_uni['Recall']:.2f}, precision {rf_uni['Precision']:.2f}.
- Sistem tek ba\u015f\u0131na karar vermek i\u00e7in de\u011fil, \u015f\u00fcpheli ilanlar\u0131 **incelemeye ay\u0131rmak** i\u00e7in uygundur.
"""
)
st.page_link("views/performance.py", label="T\u00fcm sonu\u00e7lar: Model Performans\u0131", icon=":material/monitoring:")

# --- 5) Sinirlamalar ---
st.subheader("S\u0131n\u0131rl\u0131l\u0131klar ve gelecek \u00e7al\u0131\u015fma")
# Projenin zayif yonleri ve yapilabilecek iyilestirmeler
st.markdown(
    f"""
- Veri tek bir platformdan ve \u0130ngilizce; T\u00fcrk\u00e7e ilanlarda \u00e7al\u0131\u015fmaz.
- E\u011fitim seti k\u00fc\u00e7\u00fck ({checks['train_size']:,} ilan). Tek b\u00f6lme kullan\u0131ld\u0131, \u00e7apraz do\u011frulama ve hiperparametre ayar\u0131 yap\u0131lmad\u0131.
- Yayg\u0131n kelimeler (stop words) \u00e7\u0131kar\u0131lmad\u0131; k\u00fcme analizinde bu g\u00f6r\u00fcl\u00fcyor.
- **Gelecek \u00e7al\u0131\u015fma:** \u00e7apraz do\u011frulama, SMOTE / class weight kar\u015f\u0131la\u015ft\u0131rmas\u0131, hiperparametre ayar\u0131,
  e\u015fi\u011fin uygulama amac\u0131na g\u00f6re se\u00e7ilmesi, g\u00fcncel veriyle yeniden e\u011fitim.
"""
)
