"""
Kumeleme bolumu (Veri Seti sayfasinin "Kumeleme" sekmesi).
Once tek tabloda tum kumeler, sonra secilen kumenin ayrintisi gosterilir.
Sayilar src/_06_clustering.py tarafindan outputs/cluster_summary.json dosyasina yazilir.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def interpret(cluster, real):
    """Kumenin sayilarina bakarak kisa yorum uretir (sayilar dosyadan gelir)."""
    rates, size = cluster["rates"], cluster["size"]
    length, unique = cluster["median_length"], cluster["unique_titles"]
    name = cluster["name"]

    if name == "Evden, yarı zamanlı iş":
        return (
            f"En belirgin dolandırıcılık profili. Metinler çok kısa (medyan {length:,} karakter, gerçek "
            f"ilanlarda {real['median_length']:,}), şirket logosu yalnızca %{rates['logo']:.0f}, başvuru sorusu "
            f"%{rates['questions']:.0f}. Dil: nakit kazanç, evden çalışma, deneyim gerekmez."
        )
    if name == "Petrol ve gaz sektörü":
        return (
            f"Tek sektöre ait mühendislik ilanları ({unique} farklı başlık). Metinler uzun (medyan {length:,} karakter), "
            f"başvuru sorusu %{rates['questions']:.0f}. Aynı ifadelerin tekrarı, büyük olasılıkla tek bir "
            "şablonun kopyalandığını gösteriyor."
        )
    if name == "İşe alım ve bonus":
        return (
            f"Yapısal olarak gerçek ilana benziyor: logo %{rates['logo']:.0f}, başvuru sorusu %{rates['questions']:.0f}, "
            f"uzaktan çalışma %{rates['telecommuting']:.0f}. Metinler en uzun küme (medyan {length:,} karakter). "
            "Sahte olduğu yapısal özelliklerden anlaşılmıyor; bu tür ilanların yakalanması daha zor olabilir."
        )
    return (
        f"Belirgin bir tema yok. {size} ilanla sahtelerin çoğunluğunu oluşturuyor ({unique} farklı başlık). "
        "Öne çıkan kelimeler 'and, to, the' gibi yaygın kelimeler (stop word çıkarılmadı)."
    )


def show_clusters():
    path = OUT_DIR / "cluster_summary.json"
    if not path.exists():
        st.warning("Küme özeti yok. Önce `python src/_06_clustering.py` çalıştırın.")
        return

    data = json.loads(path.read_text(encoding="utf-8"))
    clusters, real, all_fake = data["clusters"], data["real"], data["all_fake"]

    st.markdown(
        f"K-Means, **yalnızca {all_fake['size']} sahte ilan** üzerinde çalıştırıldı ve **{len(clusters)} küme** buldu. "
        "Amaç sınıflandırma değil, sahte ilanlarda ortak bir kalıp olup olmadığını keşfetmektir."
    )

    # --- Tek tablo: tum kumeler + karsilastirma satirlari ---
    pct = lambda value: f"%{value:.0f}"
    rows = [
        {
            "Küme": f"Küme {c['id']}",
            "Ad": c["name"],
            "İlan": str(c["size"]),
            "Oran": f"%{c['share']:.1f}",
            "Öne çıkan ifadeler": ", ".join(c["terms"][:5]),
            "Logo var": pct(c["rates"]["logo"]),
            "Soru var": pct(c["rates"]["questions"]),
            "Uzaktan": pct(c["rates"]["telecommuting"]),
            "Medyan uzunluk": f"{c['median_length']:,}",
        }
        for c in clusters
    ]
    for label, group, size in [("Tüm sahte ilanlar", all_fake, all_fake["size"]), ("Gerçek ilanlar (karşılaştırma)", real, None)]:
        rows.append({
            "Küme": "-", "Ad": label, "İlan": str(size) if size else "-", "Oran": "-", "Öne çıkan ifadeler": "-",
            "Logo var": pct(group["rates"]["logo"]), "Soru var": pct(group["rates"]["questions"]),
            "Uzaktan": pct(group["rates"]["telecommuting"]), "Medyan uzunluk": f"{group['median_length']:,}",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Logo, soru ve uzaktan sütunları ilanların yüzde kaçında o özellik olduğunu gösterir. Uzunluk karakter sayısıdır.")

    # --- Secilen kumenin ayrintisi ---
    st.markdown("**Bir kümeyi ayrıntılı incele**")
    choice = st.radio(
        "Küme", clusters, format_func=lambda c: f"Küme {c['id']} · {c['name']}",
        horizontal=True, label_visibility="collapsed", key="cluster_choice",
    )

    with st.container(border=True):
        st.markdown(f"#### Küme {choice['id']} · {choice['name']}")
        st.markdown(interpret(choice, real))

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("İlan sayısı", f"{choice['size']} (%{choice['share']:.0f})", border=True)
        col2.metric("Logo var", pct(choice["rates"]["logo"]), border=True)
        col3.metric("Başvuru sorusu var", pct(choice["rates"]["questions"]), border=True)
        col4.metric("Uzaktan çalışma", pct(choice["rates"]["telecommuting"]), border=True)

        st.markdown("**Öne çıkan ifadeler:** " + ", ".join(f"*{t}*" for t in choice["terms"]))
        st.markdown(
            "**En sık başlıklar:** "
            + ", ".join(f"{title} ({count})" for title, count in choice["top_titles"])
        )

        st.markdown("**Kümeyi en iyi temsil eden ilanlar** (küme merkezine en yakın 3 ilan)")
        for example in choice["examples"]:
            with st.expander(example["title"]):
                st.text(example["snippet"] + "...")

    # --- Gorseller ---
    with st.expander("Grafikler: kümelerin 2 boyutlu görünümü ve kelimeleri"):
        st.image(str(OUT_DIR / "figures" / "07_clustering.png"))
        st.image(str(OUT_DIR / "figures" / "08_cluster_terms.png"))

    st.caption(
        "Sınırlılıklar: küme sayısı (4) bir ölçütle seçilmedi. Yaygın kelimeler (stop words) çıkarılmadığı için "
        "Küme 0 ve 3'te 'the, and, to' görünüyor. Küme adları ifadelere bakılarak elle verildi."
    )
