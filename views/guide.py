"""
Sayfa 5: Sunum Rehberi
Olasi hoca sorularina kisa cevaplar ve projede nelerin yapildigi.
Sayilar sonuc dosyalarindan okunur, boylece rehber guncel kalir.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

st.title("Sunum Rehberi")
st.caption("Her soru için kısa cevap ve projede nerede gösterileceği.")

if not (OUT_DIR / "evaluation_results.csv").exists():
    st.warning("Sonuç dosyaları yok. Önce `python -m src._07_evaluation` çalıştırın.")
    st.stop()

results = pd.read_csv(OUT_DIR / "evaluation_results.csv")
info = json.loads((OUT_DIR / "evaluation_info.json").read_text(encoding="utf-8"))
checks = info["checks"]


def row(model, scenario):
    """Bir modelin bir testteki sonuc satiri."""
    return results[(results["Model"] == model) & (results["Senaryo"] == scenario)].iloc[0]


rf_bal = row("Random Forest", "Dengeli test")
rf_real = row("Random Forest", "Gerçek dağılım testi")
rf_uni = row("Random Forest", "Benzersiz ilan testi")
lr_real = row("Lojistik Regresyon", "Gerçek dağılım testi")
sizes = checks["sizes"]

with st.expander("30 saniyelik proje özeti", expanded=True):
    st.markdown(
        f"""
Sahte iş ilanlarını metinlerinden ve yapısal özelliklerinden (logo, başvuru sorusu, uzaktan çalışma)
otomatik tespit eden bir sistem kurduk. Veri: EMSCAD, {sizes['raw']:,} ilan, yaklaşık %5'i sahte.
Veriyi temizledik ({sizes['cleaned']:,} ilan kaldı), sahte ve gerçek sayısını eşitledik ({sizes['balanced']:,} ilan),
metni TF-IDF ile sayıya çevirdik ve üç modeli karşılaştırdık: Lojistik Regresyon, Random Forest, Naive Bayes.
Ayrıca sahte ilanlarda ortak kalıp var mı diye K-Means ile kümeledik.
"""
    )

st.subheader("Hoca sorabilir")

with st.expander("1. Veri sızıntısı (data leakage) var mı?"):
    st.markdown(
        f"""
**Kısa cevap:** Bulduğumuz sızıntıyı düzelttik, geriye kalan bir benzerlik sorununu ayrı bir testle ölçtük.

- **Düzeltilen:** TF-IDF önceden tüm veriye öğretiliyordu, yani test ilanları kelime dağarcığını etkiliyordu.
  Artık önce bölüyoruz, TF-IDF'i yalnızca eğitim verisine öğretiyoruz. Sonuçlar neredeyse değişmedi
  (Random Forest F1 0,919 → 0,927), yani sızıntı sonuçları şişirmemişti.
- **Kontrol edildi:** eğitim ve testte aynı ilan numarası: {checks['id_overlap']}, birebir aynı metin: {checks['text_overlap']}.
- **Kalan sorun:** test sahte ilanlarının %{checks['near_duplicate_fake_pct']}'i eğitimdeki bir ilana %90+ benziyor
  (sahte ilanlar şablonla yazılıyor). Bu yüzden "Benzersiz ilan testi" ekledik.

**Nerede gösterilir:** Model Performansı → "Veri sızıntısı ve güvenilirlik kontrolleri".
"""
    )

with st.expander("2. Neden undersampling? Teste de uygulandı mı?"):
    st.markdown(
        f"""
Veride sahte ilan yalnızca yaklaşık %5. Hepsini olduğu gibi eğitirsek model "hepsi gerçek" diyerek %95 doğruluk alır
ve hiçbir şey öğrenmez. Hocanın önerdiği gibi sahte sayısı kadar ({sizes['balanced'] // 2:,}) gerçek ilan seçtik.

- **Dengeli test:** evet, gerçek ilanlar undersampling ile seçildi. Yapay bir ortamdır.
- **Gerçek dağılım testi:** hayır, uygulanmadı. Gerçek ilan sayısı gerçek orana göre artırıldı
  ({int(rf_real['Gerçek ilan']):,} gerçek, {int(rf_real['Sahte ilan'])} sahte).
- **Bedeli:** {sizes['cleaned'] - sizes['balanced']:,} ilan eğitime hiç girmedi. Daha fazla veriyle
  (ör. SMOTE ya da class weight) sonuç değişebilir.
"""
    )

with st.expander("3. Neden sadece accuracy'ye bakmadınız?"):
    st.markdown(
        f"""
Dengesiz veride accuracy yanıltır: gerçek dağılım testinde Random Forest'ın accuracy'si {rf_real['Accuracy']:.2f} görünür
ama precision yalnızca {rf_real['Precision']:.2f}. Bu yüzden precision, recall, F1 ve PR-AUC'yi birlikte raporladık.

- **Recall:** sahte ilanların kaçını yakaladık ({rf_real['Recall']:.2f})
- **Precision:** "sahte" dediklerimizin kaçı gerçekten sahte ({rf_real['Precision']:.2f})
- **PR-AUC:** nadir sınıfta ROC-AUC'den daha dürüst bir ölçüt

**Nerede gösterilir:** Model Performansı → Ayrıntılı sonuçlar → Karışıklık matrisleri.
"""
    )

with st.expander("4. Lojistik Regresyon'un precision'ı neden bu kadar düşük?"):
    st.markdown(
        f"""
Gerçek dağılım testinde Lojistik Regresyon {int(lr_real['Yanlış alarm'])} yanlış alarm verirken Random Forest
{int(rf_real['Yanlış alarm'])} verdi. Aynı sahte ilanları yakalıyorlar ama LR gerçek ilanların daha büyük kısmına
"sahte" diyor.

**Olası nedenler (kanıtlanmış değil):** model 5.003 özellikle yalnızca 1.075 ilanla eğitildi, lineer bir model ve
`class_weight='balanced'` sahte sınıfa ek ağırlık veriyor. Eşiği yükseltmek yanlış alarmı azaltır
(Model Performansı → Karar eşiği analizi).
"""
    )

with st.expander("5. TF-IDF ile yapısal özellikler nasıl birleşti?"):
    st.markdown(
        """
TF-IDF metinden 5.000 sayı üretir (kelime ve kelime çiftlerinin ağırlığı). Yapısal özellikler 3 tane 0/1 değeridir:
uzaktan çalışma, logo var mı, başvuru sorusu var mı. İkisi yan yana yapıştırılarak (`hstack`) 5.003 sütunluk
tek bir tabloya dönüşür ve modele bu verilir.

**Kodda:** `src/_04_feature_engineering.py` → `to_matrix`.
"""
    )

with st.expander("6. Model bu ilanı neden sahte buldu?"):
    st.markdown(
        """
Her kelimeyi tek tek ilandan çıkarıp sahte olasılığının ne kadar değiştiğine bakıyoruz (occlusion yöntemi).
Olasılığı çok düşüren kelime, ilanı sahte yönüne itiyordur. Üç modelle de çalışır.

**Nerede gösterilir:** Yeni Analiz → bir ilan analiz et → "Model bu kararı neden verdi?"
Hazır örnek butonlarıyla canlı demo yapılabilir.
"""
    )

with st.expander("7. Karar eşiği nedir?"):
    st.markdown(
        """
Model "%70 sahte" gibi bir olasılık verir. Eşik, kaçtan sonra "sahte" diyeceğimizi belirler (varsayılan %50).
Eşiği yükseltirsek yanlış alarm azalır ama bazı sahte ilanlar kaçar. Hangisinin daha kötü olduğu uygulamaya bağlıdır:
bir iş arayanı dolandırıcıdan korumak için kaçırmamak, bir platform için gereksiz engellememek önemlidir.

**Nerede gösterilir:** Model Performansı → Karar eşiği analizi.
"""
    )

with st.expander("8. Kümeleme ne buldu?"):
    st.markdown(
        """
K-Means yalnızca sahte ilanlarda çalıştırıldı. Bir küme klasik dolandırıcılık dilini topluyor
(*part time, cash, home, free, experience required*), bir küme tek bir sektöre (petrol ve gaz) ait şablonu.
Yani sahte ilanlar rastgele değil, tekrar eden kalıplarla yazılıyor. Bu, aynı zamanda test sahtelerinin
neden eğitimdekilere benzediğini de açıklar.

**Nerede gösterilir:** Veri Seti → Kümeleme.
"""
    )

with st.expander("9. Sınırlılıklarınız neler?"):
    st.markdown(
        f"""
- Veri 2012-2014 yılları arasında tek bir platformdan (Workable) toplandı, İngilizce. Türkçe ilanlarda çalışmaz.
- Eğitim seti küçük ({checks['train_size']:,} ilan), tek bir eğitim/test bölmesi kullanıldı (çapraz doğrulama yok).
- Hiperparametre ayarı yapılmadı.
- Sahte ilanlar şablonlu olduğu için yeni tip dolandırıcılıkta performans düşer:
  benzersiz ilanlarda Random Forest recall {rf_uni['Recall']:.2f}, precision {rf_uni['Precision']:.2f}.
- Sistem karar vermek için değil, insanın inceleyeceği ilanları ayırmak için uygundur.
"""
    )

st.subheader("Bu güncellemede ne yapıldı?")
st.markdown(
    """
| Değişiklik | Neden |
|---|---|
| TF-IDF yalnızca eğitim verisine öğretiliyor | Test verisi kelime dağarcığını etkilemesin (sızıntı) |
| Üçüncü test: benzersiz ilanlar | Şablonlu sahte ilanlar sonucu şişirmesin |
| PR-AUC, karışıklık matrisi, hata örnekleri | Dengesiz veride accuracy yetmez |
| Karar eşiği analizi | Precision ve recall arasındaki dengeyi göstermek |
| Otomatik güvenilirlik kontrolleri | Sızıntı sorusuna sayıyla cevap vermek |
| "Model neden bu kararı verdi?" | Açıklanabilirlik |
| Hazır örnek ilanlar | Canlı demoda yazım hatası riski olmasın; örnekler eğitimde kullanılmamış gerçek ilanlar |
| Kümeleme sekmesi | Denetimsiz öğrenme çalışması da arayüzde görünsün |
"""
)
