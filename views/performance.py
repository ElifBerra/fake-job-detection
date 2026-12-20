"""
Sayfa 4: Model Performansi
Modellerin test sonuclarini, veri sizintisi kontrollerini, esik analizini
ve hata orneklerini gosterir. Sayilar src/_07_evaluation.py tarafindan uretilir.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from views.charts import grouped_bar, lines

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
BALANCED, REALISTIC, UNIQUE = "Dengeli test", "Gerçek dağılım testi", "Benzersiz ilan testi"
SCENARIO_TEXT = {
    BALANCED: "Test setinde sahte ve gerçek ilan sayısı neredeyse eşit. Gerçek ilanlar undersampling ile seçildi.",
    REALISTIC: "Sahte ilanlar aynı, gerçek ilanlar temiz verideki orana göre çoğaltıldı. Test setine undersampling uygulanmadı.",
    UNIQUE: "Gerçek dağılım testinden, eğitimdeki bir ilana %90 ve üzeri benzeyen ilanlar çıkarıldı. En sert test budur.",
}

st.title("Model Performansı")
st.caption("Aynı eğitilmiş modeller üç farklı test setinde ölçüldü.")

if not (OUT_DIR / "evaluation_results.csv").exists() or not (OUT_DIR / "evaluation_info.json").exists():
    st.warning("Sonuç dosyaları yok. Önce `python -m src._07_evaluation` çalıştırın.")
    st.stop()

results = pd.read_csv(OUT_DIR / "evaluation_results.csv")
info = json.loads((OUT_DIR / "evaluation_info.json").read_text(encoding="utf-8"))
checks = info["checks"]

# --- 1) Ozet: uc testte F1 ---
st.subheader("Karşılaştırma özeti")
f1 = results.pivot(index="Model", columns="Senaryo", values="F1")[[BALANCED, REALISTIC, UNIQUE]]
st.dataframe(f1.reset_index().rename_axis(columns=None), hide_index=True, width="stretch")
# Yatay eksen test senaryolari (mantikli sirayla), renkler modeller
grouped_bar(f1.T)
st.caption("F1 skoru. Testler sağa doğru zorlaşır: dengeli → gerçek dağılım → benzersiz ilanlar.")

# --- 2) Her senaryo: tablo + karisiklik matrisleri ---
st.subheader("Ayrıntılı sonuçlar")
tabs = st.tabs([BALANCED, REALISTIC, UNIQUE])
for tab, scenario in zip(tabs, [BALANCED, REALISTIC, UNIQUE]):
    with tab:
        st.caption(SCENARIO_TEXT[scenario])
        table = results[results["Senaryo"] == scenario].drop(columns=["Senaryo", "Doğru gerçek"])
        st.dataframe(table, hide_index=True, width="stretch")

        # Karisiklik matrisi: satir = gercek durum, sutun = modelin dedigi
        st.markdown("**Karışıklık matrisleri**")
        columns = st.columns(3)
        for column, (_, row) in zip(columns, results[results["Senaryo"] == scenario].iterrows()):
            matrix = pd.DataFrame(
                [[row["Doğru gerçek"], row["Yanlış alarm"]], [row["Kaçan sahte"], row["Yakalanan sahte"]]],
                index=["Gerçek ilan", "Sahte ilan"],
                columns=["Gerçek dendi", "Sahte dendi"],
            )
            column.caption(row["Model"])
            column.dataframe(matrix, width="stretch")

# --- 3) Esik analizi ---
st.subheader("Karar eşiği analizi")
st.caption(
    "Model her ilana bir sahte olasılığı verir. Eşik, bu olasılığın kaçtan sonra "
    "'sahte' sayılacağını belirler. Varsayılan 0,5'tir. Gerçek dağılım testi üzerinde gösterilir."
)
model_choice = st.selectbox("Model", list(info["thresholds"]), key="threshold_model")
curve = pd.DataFrame(info["thresholds"][model_choice]).set_index("threshold")
lines(curve[["precision", "recall", "f1"]], "Karar eşiği")
st.dataframe(
    curve.reset_index().rename(columns={
        "threshold": "Eşik", "precision": "Precision", "recall": "Recall", "f1": "F1",
        "false_alarms": "Yanlış alarm", "missed_fakes": "Kaçan sahte",
    }),
    hide_index=True, width="stretch",
)
st.caption(
    "Eşik yükseldikçe yanlış alarm azalır ama kaçan sahte ilan artar. "
    "Hangisinin daha maliyetli olduğuna uygulama amacı karar verir."
)

# --- 4) Hata ornekleri ---
st.subheader("Hata örnekleri (Random Forest, gerçek dağılım testi)")
col_fp, col_fn = st.columns(2)
for column, key, heading in [
    (col_fp, "false_positives", "Yanlış alarm: gerçek ilana 'sahte' dendi"),
    (col_fn, "false_negatives", "Kaçan sahte: sahte ilana 'gerçek' dendi"),
]:
    column.markdown(f"**{heading}**")
    for example in info["errors"][key]:
        with column.container(border=True):
            st.markdown(f"{example['title']}  \nSahte olasılığı: %{example['prob'] * 100:.0f}")
            st.caption(example["snippet"] + "...")

# --- 5) Guvenilirlik kontrolleri ---
st.subheader("Veri sızıntısı ve güvenilirlik kontrolleri")
sizes = checks["sizes"]
st.markdown(
    f"**Veri akışı:** {sizes['raw']:,} ham ilan → {sizes['cleaned']:,} temiz ilan → "
    f"{sizes['balanced']:,} dengeli ilan → {checks['train_size']:,} eğitim"
)
rows = [
    ("Eğitim ve testte aynı ilan numarası", f"{checks['id_overlap']} ilan", checks["id_overlap"] == 0),
    ("Eğitim ve testte birebir aynı metin", f"{checks['text_overlap']} ilan", checks["text_overlap"] == 0),
    ("TF-IDF yalnızca eğitim metninden öğrenildi", "Evet" if checks["tfidf_fit_on_train_only"] else "Hayır",
     checks["tfidf_fit_on_train_only"]),
    ("Dengeli teste undersampling uygulandı", "Evet (gerçek ilanlar seçilerek)", True),
    ("Gerçek dağılım testine undersampling uygulandı", "Hayır", True),
    (f"Testte eğitimdekine %{checks['similarity_limit'] * 100:.0f}+ benzeyen sahte ilan",
     f"%{checks['near_duplicate_fake_pct']}", False),
    (f"Testte eğitimdekine %{checks['similarity_limit'] * 100:.0f}+ benzeyen gerçek ilan",
     f"%{checks['near_duplicate_real_pct']}", checks["near_duplicate_real_pct"] < 10),
]
st.dataframe(
    pd.DataFrame(rows, columns=["Kontrol", "Sonuç", "Sorun yok"]).assign(**{"Sorun yok": lambda d: d["Sorun yok"].map({True: "✅", False: "⚠️"})}),
    hide_index=True, width="stretch",
)
st.warning(
    f"Sahte ilanlar şablonla üretildiği için test sahtelerinin %{checks['near_duplicate_fake_pct']}'i "
    "eğitimdeki bir ilanın neredeyse kopyası. Bu, sonuçları iyimser gösterebilir. "
    "Bu yüzden 'Benzersiz ilan testi' de raporlandı."
)

# --- 6) Yorum: sayilar tablodan okunur ---
st.subheader("Sonuçlar nasıl okunmalı?")
rf = results[results["Model"] == "Random Forest"].set_index("Senaryo")
st.markdown(
    f"""
- **Dengeli testte** Random Forest F1 = {rf.at[BALANCED, 'F1']:.2f}. Bu, iki sınıfın eşit olduğu yapay bir ortamdır.
- **Gerçek dağılımda** sahtelerin %{rf.at[REALISTIC, 'Recall'] * 100:.0f}'ı yakalanıyor (recall) ama
  precision {rf.at[BALANCED, 'Precision']:.2f} → {rf.at[REALISTIC, 'Precision']:.2f} düşüyor:
  yanlış alarm {rf.at[BALANCED, 'Yanlış alarm']} → {rf.at[REALISTIC, 'Yanlış alarm']}.
- **Benzersiz ilanlarda** recall {rf.at[UNIQUE, 'Recall']:.2f}, precision {rf.at[UNIQUE, 'Precision']:.2f}:
  yeni tip sahte ilanlarda performans daha düşük.
- **ROC-AUC** sınıf oranından az etkilenir, bu yüzden iyimser görünür. **PR-AUC** nadir sınıf
  (sahte ilan) için daha dürüst bir ölçüttür: Random Forest için {rf.at[BALANCED, 'PR-AUC']:.2f} →
  {rf.at[REALISTIC, 'PR-AUC']:.2f}.
- Sonuç: sistem tek başına karar vermek için değil, şüpheli ilanları **incelemeye ayırmak** için uygundur.
"""
)

with st.expander("Ölçütler ne anlama geliyor?"):
    st.markdown(
        """
- **Accuracy:** tüm tahminlerin doğru olma oranı. Dengesiz veride yanıltıcıdır.
- **Precision:** "sahte" dediklerimizin gerçekten sahte olma oranı
- **Recall:** sahte ilanların yakalanma oranı
- **F1:** precision ve recall'un harmonik ortalaması
- **ROC-AUC:** modelin iki sınıfı ayırma gücü (1.0 en iyi)
- **PR-AUC:** precision-recall eğrisinin altındaki alan; nadir sınıfta daha duyarlı ölçüt
- **Yanlış alarm:** gerçek olduğu halde sahte denen ilan sayısı
"""
    )
