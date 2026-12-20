"""
Kumeleme bolumu (Veri Seti sayfasinin "Kumeleme" sekmesi).
Once tek tabloda tum kumeler, sonra secilen kumenin ayrintisi gosterilir.
Sayilar src/_06_clustering.py tarafindan outputs/cluster_summary.json dosyasina yazilir.

BU DOSYADA NE VAR:
- interpret      : her kume icin sayilara bakarak kisa yorum uretir
- show_clusters  : ozet tablo, kume secimi, ornek ilanlar ve grafikler

TABLODAKI SAYILAR HANGI VERIDEN?
- Kume satirlari: temiz verideki 672 sahte ilan (egitim/test ayrimi yok).
- 'Gercek ilanlar (karsilastirma)': temiz verideki 14.890 gercek ilan.
- Medyan uzunluk: ilanin 'text' sutununun (baslik + sirket profili + aciklama + gereksinimler + yan haklar)
  karakter sayisinin ORTANCASI; yani ilanlarin yarisi bundan kisa, yarisi uzundur. Ortalama yerine ortanca
  kullanilir cunku cok uzun birkac ilan ortalamayi bozar.
- Logo / Soru / Uzaktan: o kumedeki ilanlarin yuzde kacinda ozellik 1 (var).
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def interpret(cluster, real):
    """Kumenin sayilarina bakarak kisa yorum uretir (sayilar dosyadan gelir)."""
    # Kisaltmalar: yapisal oranlar, ilan sayisi, medyan uzunluk, farkli baslik sayisi, kume adi
    rates, size = cluster["rates"], cluster["size"]
    length, unique = cluster["median_length"], cluster["unique_titles"]
    name = cluster["name"]

    # Kume adina gore ilgili yorum metni dondurulur
    if name == "Evden, yar\u0131 zamanl\u0131 i\u015f":
        return (
            f"En belirgin doland\u0131r\u0131c\u0131l\u0131k profili. Metinler \u00e7ok k\u0131sa (medyan {length:,} karakter, ger\u00e7ek "
            f"ilanlarda {real['median_length']:,}), \u015firket logosu yaln\u0131zca %{rates['logo']:.0f}, ba\u015fvuru sorusu "
            f"%{rates['questions']:.0f}. Dil: nakit kazan\u00e7, evden \u00e7al\u0131\u015fma, deneyim gerekmez."
        )
    if name == "Petrol ve gaz sekt\u00f6r\u00fc":
        return (
            f"Tek sekt\u00f6re ait m\u00fchendislik ilanlar\u0131 ({unique} farkl\u0131 ba\u015fl\u0131k). Metinler uzun (medyan {length:,} karakter), "
            f"ba\u015fvuru sorusu %{rates['questions']:.0f}. Ayn\u0131 ifadelerin tekrar\u0131, b\u00fcy\u00fck olas\u0131l\u0131kla tek bir "
            "\u015fablonun kopyaland\u0131\u011f\u0131n\u0131 g\u00f6steriyor."
        )
    if name == "\u0130\u015fe al\u0131m ve bonus":
        return (
            f"Yap\u0131sal olarak ger\u00e7ek ilana benziyor: logo %{rates['logo']:.0f}, ba\u015fvuru sorusu %{rates['questions']:.0f}, "
            f"uzaktan \u00e7al\u0131\u015fma %{rates['telecommuting']:.0f}. Metinler en uzun k\u00fcme (medyan {length:,} karakter). "
            "Sahte oldu\u011fu yap\u0131sal \u00f6zelliklerden anla\u015f\u0131lm\u0131yor; bu t\u00fcr ilanlar\u0131n yakalanmas\u0131 daha zor olabilir."
        )
    # Diger durum: genel ve karisik kume
    return (
        f"Belirgin bir tema yok. {size} ilanla sahtelerin \u00e7o\u011funlu\u011funu olu\u015fturuyor ({unique} farkl\u0131 ba\u015fl\u0131k). "
        "\u00d6ne \u00e7\u0131kan kelimeler 'and, to, the' gibi yayg\u0131n kelimeler (stop word \u00e7\u0131kar\u0131lmad\u0131)."
    )


def show_clusters():
    """Kumeleme sekmesinin tamamini cizer: ozet tablo, kume ayrintisi, grafikler."""
    # Ozet dosyasi yoksa kullaniciyi uyar
    path = OUT_DIR / "cluster_summary.json"
    if not path.exists():
        st.warning("K\u00fcme \u00f6zeti yok. \u00d6nce `python src/_06_clustering.py` \u00e7al\u0131\u015ft\u0131r\u0131n.")
        return

    # clusters: kume listesi, real: gercek ilan ozeti, all_fake: tum sahte ilanlarin ozeti
    data = json.loads(path.read_text(encoding="utf-8"))
    clusters, real, all_fake = data["clusters"], data["real"], data["all_fake"]

    # Sayfanin ust aciklamasi
    st.markdown(
        f"K-Means, **yaln\u0131zca {all_fake['size']} sahte ilan** \u00fczerinde \u00e7al\u0131\u015ft\u0131r\u0131ld\u0131 ve **{len(clusters)} k\u00fcme** buldu. "
        "Ama\u00e7 s\u0131n\u0131fland\u0131rma de\u011fil, sahte ilanlarda ortak bir kal\u0131p olup olmad\u0131\u011f\u0131n\u0131 ke\u015ffetmektir."
    )

    # --- Tek tablo: tum kumeler + karsilastirma satirlari ---
    # pct: 82.5 -> "%82" gibi yuzde yazisi
    # pct: 82.5 -> '%82' (yuvarlayip yuzde isareti ekler).
    pct = lambda value: f"%{value:.0f}"
    # Her kume icin bir tablo satiri
    rows = [
        {
            "K\u00fcme": f"K\u00fcme {c['id']}",
            "Ad": c["name"],
            "\u0130lan": str(c["size"]),
            "Oran": f"%{c['share']:.1f}",
            "\u00d6ne \u00e7\u0131kan ifadeler": ", ".join(c["terms"][:5]),
            "Logo var": pct(c["rates"]["logo"]),
            "Soru var": pct(c["rates"]["questions"]),
            "Uzaktan": pct(c["rates"]["telecommuting"]),
            "Medyan uzunluk": f"{c['median_length']:,}",
        }
        for c in clusters
    ]
    # Karsilastirma icin iki ek satir: tum sahteler ve gercek ilanlar
    for label, group, size in [("T\u00fcm sahte ilanlar", all_fake, all_fake["size"]), ("Ger\u00e7ek ilanlar (kar\u015f\u0131la\u015ft\u0131rma)", real, None)]:
        rows.append({
            "K\u00fcme": "-", "Ad": label, "\u0130lan": str(size) if size else "-", "Oran": "-", "\u00d6ne \u00e7\u0131kan ifadeler": "-",
            "Logo var": pct(group["rates"]["logo"]), "Soru var": pct(group["rates"]["questions"]),
            "Uzaktan": pct(group["rates"]["telecommuting"]), "Medyan uzunluk": f"{group['median_length']:,}",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Logo, soru ve uzaktan s\u00fctunlar\u0131 ilanlar\u0131n y\u00fczde ka\u00e7\u0131nda o \u00f6zellik oldu\u011funu g\u00f6sterir. Uzunluk karakter say\u0131s\u0131d\u0131r.")

    # --- Secilen kumenin ayrintisi ---
    st.markdown("**Bir k\u00fcmeyi ayr\u0131nt\u0131l\u0131 incele**")
    # Kume secimi: secilen kumenin sozlugu choice icinde tutulur
    choice = st.radio(
        "K\u00fcme", clusters, format_func=lambda c: f"K\u00fcme {c['id']} \u00b7 {c['name']}",
        horizontal=True, label_visibility="collapsed", key="cluster_choice",
    )

    with st.container(border=True):
        st.markdown(f"#### K\u00fcme {choice['id']} \u00b7 {choice['name']}")
        st.markdown(interpret(choice, real))

        # Dort ozet kutusu yan yana
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("\u0130lan say\u0131s\u0131", f"{choice['size']} (%{choice['share']:.0f})", border=True)
        col2.metric("Logo var", pct(choice["rates"]["logo"]), border=True)
        col3.metric("Ba\u015fvuru sorusu var", pct(choice["rates"]["questions"]), border=True)
        col4.metric("Uzaktan \u00e7al\u0131\u015fma", pct(choice["rates"]["telecommuting"]), border=True)

        st.markdown("**\u00d6ne \u00e7\u0131kan ifadeler:** " + ", ".join(f"*{t}*" for t in choice["terms"]))
        st.markdown(
            "**En s\u0131k ba\u015fl\u0131klar:** "
            + ", ".join(f"{title} ({count})" for title, count in choice["top_titles"])
        )

        # Kume merkezine en yakin 3 ilan, her biri acilir kutuda
        st.markdown("**K\u00fcmeyi en iyi temsil eden ilanlar** (k\u00fcme merkezine en yak\u0131n 3 ilan)")
        for example in choice["examples"]:
            with st.expander(example["title"]):
                st.text(example["snippet"] + "...")

    # --- Gorseller (07 ve 08 numarali adimlarda uretilen resimler) ---
    with st.expander("Grafikler: k\u00fcmelerin 2 boyutlu g\u00f6r\u00fcn\u00fcm\u00fc ve kelimeleri"):
        st.image(str(OUT_DIR / "figures" / "07_clustering.png"))
        st.image(str(OUT_DIR / "figures" / "08_cluster_terms.png"))

    # Sinirliliklar notu
    st.caption(
        "S\u0131n\u0131rl\u0131l\u0131klar: k\u00fcme say\u0131s\u0131 (4) bir \u00f6l\u00e7\u00fctle se\u00e7ilmedi. Yayg\u0131n kelimeler (stop words) \u00e7\u0131kar\u0131lmad\u0131\u011f\u0131 i\u00e7in "
        "K\u00fcme 0 ve 3'te 'the, and, to' g\u00f6r\u00fcn\u00fcyor. K\u00fcme adlar\u0131 ifadelere bak\u0131larak elle verildi."
    )
