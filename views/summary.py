"""
Sayfa 5: Proje Ozeti
Yontem, tasarim kararlari ve sonuclarin tek sayfada ozeti.
Her karar icin kanitin gosterildigi sayfaya baglanti vardir.
Sayilar sonuc dosyalarindan okunur, boylece sayfa guncel kalir.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

st.title("Proje Özeti")
st.caption("Yöntem, tasarım kararları ve sonuçlar. Her kararın kanıtı ilgili sayfada.")

if not (OUT_DIR / "evaluation_results.csv").exists() or not (OUT_DIR / "evaluation_info.json").exists():
    st.warning("Sonuç dosyaları yok. Önce `python -m src._07_evaluation` çalıştırın.")
    st.stop()

results = pd.read_csv(OUT_DIR / "evaluation_results.csv")
info = json.loads((OUT_DIR / "evaluation_info.json").read_text(encoding="utf-8"))
checks = info["checks"]
sizes = checks["sizes"]


def row(model, scenario):
    """Bir modelin bir testteki sonuc satiri."""
    return results[(results["Model"] == model) & (results["Senaryo"] == scenario)].iloc[0]


rf_real = row("Random Forest", "Gerçek dağılım testi")
rf_uni = row("Random Forest", "Benzersiz ilan testi")
lr_real = row("Lojistik Regresyon", "Gerçek dağılım testi")
best_threshold = max(info["thresholds"]["Random Forest"], key=lambda r: r["f1"])

# --- 1) Amac ve veri ---
st.subheader("Amaç ve veri")
st.markdown(
    f"""
Sahte iş ilanlarını metinlerinden ve yapısal özelliklerinden (logo, başvuru sorusu, uzaktan çalışma)
otomatik tespit eden bir sistem. Veri: **EMSCAD**, Ege Üniversitesi, {sizes['raw']:,} etiketli ilan
(2012-2014, Workable). İlanların yaklaşık %5'i sahte.
"""
)
st.page_link("views/dataset.py", label="Veriyi incele: Veri Seti sayfası", icon=":material/table_chart:")

# --- 2) Yontem adimlari ---
st.subheader("Yöntem")
st.dataframe(
    pd.DataFrame(
        [
            ("1", "Veri temizleme", f"HTML temizliği, tekrarların ve uç uzunlukların çıkarılması: {sizes['raw']:,} → {sizes['cleaned']:,} ilan"),
            ("2", "Dengeleme", f"Undersampling: sahte sayısı kadar gerçek ilan seçildi → {sizes['balanced']:,} ilan"),
            ("3", "Bölme", f"%80 eğitim ({checks['train_size']:,}), %20 test. TF-IDF yalnızca eğitimden öğrenilir"),
            ("4", "Özellikler", "TF-IDF (5.000 kelime ve kelime çifti) + 3 yapısal özellik = 5.003 sütun"),
            ("5", "Modeller", "Lojistik Regresyon, Random Forest, Naive Bayes"),
            ("6", "Değerlendirme", "Üç test: dengeli, gerçek dağılım, benzersiz ilanlar"),
            ("7", "Kümeleme", "Sahte ilanlarda K-Means (4 küme)"),
        ],
        columns=["Adım", "Aşama", "Ne yapıldı"],
    ),
    hide_index=True,
    width="stretch",
)

# --- 3) Tasarim kararlari ve kanitlari ---
st.subheader("Tasarım kararları ve kanıtları")

with st.container(border=True):
    st.markdown("**Dengesiz veri: undersampling**")
    st.markdown(
        "Sahte ilan çok az olduğu için sınıflar eşitlendi. Bedeli: "
        f"{sizes['cleaned'] - sizes['balanced']:,} ilan eğitime girmedi. Test iki şekilde yapıldı: "
        "dengeli (yapay) ve gerçek dağılım (undersampling uygulanmadan)."
    )
    st.page_link("views/dataset.py", label="Kanıt: Veri Seti → Karşılaştırma sekmesi", icon=":material/arrow_forward:")

with st.container(border=True):
    st.markdown("**Veri sızıntısı önlemi**")
    st.markdown(
        f"Önce bölünür, sonra TF-IDF yalnızca eğitim metninden öğrenilir. Eğitim ve testte aynı ilan: "
        f"{checks['id_overlap']}. Testteki sahte ilanların %{checks['near_duplicate_fake_pct']}'i eğitimdekine "
        "benzediği için ayrıca benzersiz ilanlarla test edildi."
    )
    st.page_link("views/performance.py", label="Kanıt: Model Performansı → Güvenilirlik kontrolleri", icon=":material/arrow_forward:")

with st.container(border=True):
    st.markdown("**Ölçüt seçimi: accuracy yerine precision, recall, F1, PR-AUC**")
    st.markdown(
        f"Gerçek dağılımda Random Forest accuracy {rf_real['Accuracy']:.2f} görünür ama precision "
        f"{rf_real['Precision']:.2f}. Sahte ilan nadir olduğu için accuracy yanıltıcıdır."
    )
    st.page_link("views/performance.py", label="Kanıt: Model Performansı → Karışıklık matrisleri", icon=":material/arrow_forward:")

with st.container(border=True):
    st.markdown("**Karar eşiği**")
    st.markdown(
        f"Varsayılan eşik 0,5'te Random Forest F1 = {rf_real['F1']:.2f}. Eşik "
        f"{best_threshold['threshold']} yapılınca F1 = {best_threshold['f1']:.2f}: yanlış alarm "
        f"{int(rf_real['Yanlış alarm'])} → {best_threshold['false_alarms']}, kaçan sahte "
        f"{int(rf_real['Kaçan sahte'])} → {best_threshold['missed_fakes']}."
    )
    st.page_link("views/performance.py", label="Kanıt: Model Performansı → Karar eşiği analizi", icon=":material/arrow_forward:")

with st.container(border=True):
    st.markdown("**Açıklanabilirlik**")
    st.markdown(
        "Her ilan için, hangi kelime ve özelliğin kararı sahte ya da gerçek yönüne ittiği gösterilir "
        "(her ögeyi tek tek çıkarıp olasılığın değişimine bakılır)."
    )
    st.page_link("views/analysis.py", label="Kanıt: Yeni Analiz → hazır örnekle analiz", icon=":material/arrow_forward:")

with st.container(border=True):
    st.markdown("**Kümeleme**")
    st.markdown(
        "Sahte ilanlar rastgele değil, tekrar eden kalıplarla yazılıyor: dolandırıcılık dili "
        "(*part time, cash, home, free*) ve tek sektöre ait şablonlar (petrol ve gaz)."
    )
    st.page_link("views/dataset.py", label="Kanıt: Veri Seti → Kümeleme sekmesi", icon=":material/arrow_forward:")

# --- 4) Sonuc ozeti ---
st.subheader("Sonuç özeti")
summary = results[results["Senaryo"] == "Gerçek dağılım testi"][
    ["Model", "Yakalanan sahte", "Kaçan sahte", "Yanlış alarm", "Precision", "Recall", "F1", "PR-AUC"]
]
st.caption("Gerçek dağılım testi (varsayılan eşik 0,5)")
st.dataframe(summary, hide_index=True, width="stretch")
st.markdown(
    f"""
- Modeller sahte ilanların büyük kısmını yakalıyor (Random Forest recall {rf_real['Recall']:.2f}),
  ama gerçek dağılımda yanlış alarm sayısı yüksek (precision {rf_real['Precision']:.2f}).
- Eğitimdekine benzemeyen yeni sahte ilanlarda recall {rf_uni['Recall']:.2f}, precision {rf_uni['Precision']:.2f}.
- Sistem tek başına karar vermek için değil, şüpheli ilanları **incelemeye ayırmak** için uygundur.
"""
)
st.page_link("views/performance.py", label="Tüm sonuçlar: Model Performansı", icon=":material/monitoring:")

# --- 5) Sinirlamalar ---
st.subheader("Sınırlılıklar ve gelecek çalışma")
st.markdown(
    f"""
- Veri tek bir platformdan ve İngilizce; Türkçe ilanlarda çalışmaz.
- Eğitim seti küçük ({checks['train_size']:,} ilan). Tek bölme kullanıldı, çapraz doğrulama ve hiperparametre ayarı yapılmadı.
- Yaygın kelimeler (stop words) çıkarılmadı; küme analizinde bu görülüyor.
- **Gelecek çalışma:** çapraz doğrulama, SMOTE / class weight karşılaştırması, hiperparametre ayarı,
  eşiğin uygulama amacına göre seçilmesi, güncel veriyle yeniden eğitim.
"""
)
