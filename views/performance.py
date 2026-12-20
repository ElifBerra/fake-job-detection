"""
Sayfa 4: Model Performansi
Modellerin dengeli ve gercek dagilimli test sonuclarini tablo olarak gosterir.
Sayilar src/_07_evaluation.py tarafindan uretilir.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

CSV_PATH = Path(__file__).resolve().parent.parent / "outputs" / "evaluation_results.csv"
BALANCED, REALISTIC = "Dengeli test", "Gerçek dağılım testi"

st.title("Model Performansı")
st.caption("Aynı eğitilmiş modeller iki farklı test setinde ölçüldü.")

if not CSV_PATH.exists():
    st.warning("Sonuç dosyası yok. Önce `python src/_07_evaluation.py` çalıştırın.")
    st.stop()

results = pd.read_csv(CSV_PATH)

# --- Ozet tablo: iki senaryo yan yana ---
st.subheader("Karşılaştırma özeti")
summary = results.pivot(index="Model", columns="Senaryo", values=["Precision", "Recall", "F1"])
# Iki katli sutun basliklari tek satira indirilir: "F1 (dengeli)"
short = {BALANCED: "dengeli", REALISTIC: "gerçek"}
summary.columns = [f"{metric} ({short[scenario]})" for metric, scenario in summary.columns]
st.dataframe(summary.reset_index(), hide_index=True, width="stretch")

st.markdown("**F1 skoru**")
st.bar_chart(results.pivot(index="Model", columns="Senaryo", values="F1"), stack=False)

# --- Her senaryonun ayrintili tablosu ---
for scenario, text in [
    (BALANCED, "Test setinde sahte ve gerçek ilan sayısı neredeyse eşit."),
    (REALISTIC, "Sahte ilanlar aynı, gerçek ilanlar gerçek hayattaki orana göre çoğaltıldı."),
]:
    st.subheader(scenario)
    st.caption(text)
    table = results[results["Senaryo"] == scenario].drop(columns="Senaryo")
    st.dataframe(table, hide_index=True, width="stretch")

# --- Yorum: sayilar tablodan okunur, elle yazilmaz ---
st.subheader("Sonuçlar nasıl okunmalı?")
rf = results[results["Model"] == "Random Forest"].set_index("Senaryo")
st.markdown(
    f"""
- **Recall iki testte aynı** (Random Forest: {rf.at[REALISTIC, 'Recall']:.2f}),
  çünkü sahte ilanlar aynı: model sahtelerin büyük kısmını yakalıyor.
- **Precision düşüyor** ({rf.at[BALANCED, 'Precision']:.2f} → {rf.at[REALISTIC, 'Precision']:.2f}):
  gerçek ilan sayısı artınca yanlış alarm sayısı da artıyor
  ({rf.at[BALANCED, 'Yanlış alarm']} → {rf.at[REALISTIC, 'Yanlış alarm']}).
- **ROC-AUC neredeyse değişmiyor**, çünkü sınıf oranından pek etkilenmez.
- Bu yüzden sistem tek başına karar vermek için değil, şüpheli ilanları
  **incelemeye ayırmak** için uygundur.
"""
)

with st.expander("Ölçütler ne anlama geliyor?"):
    st.markdown(
        """
- **Accuracy:** tüm tahminlerin doğru olma oranı
- **Precision:** "sahte" dediklerimizin gerçekten sahte olma oranı
- **Recall:** sahte ilanların yakalanma oranı
- **F1:** precision ve recall'un harmonik ortalaması
- **ROC-AUC:** modelin iki sınıfı ayırma gücü (1.0 en iyi)
- **Yanlış alarm:** gerçek olduğu halde sahte denen ilan sayısı
"""
    )
