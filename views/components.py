"""
Birden fazla sayfada kullanilan ortak arayuz parcalari.

BU DOSYADA NE VAR: reset_analysis (formu sifirla), show_result (sonuc karti), show_explanation (neden grafigi), show_signals (yapisal uyarilar).
"""

import pandas as pd
import streamlit as st

from src.model_service import explain
from views.charts import horizontal_bar


def reset_analysis():
    """Analiz sayfasini sifirlar: eski sonuc silinir, form bosaltilir."""
    st.session_state.pop("last_id", None)
    st.session_state.pop("example_note", None)
    # Form anahtari degisince Streamlit formu bos olarak yeniden olusturur
    st.session_state["form_id"] = st.session_state.get("form_id", 0) + 1


def show_result(record):
    """Tahmin sonucunu kart seklinde gosterir."""
    fake_prob = record["fake_prob"]
    is_fake = record["prediction"] == 1

    # Sonuca gore kirmizi ya da yesil bilgi kutusu
    if is_fake:
        st.error("**\u015e\u00fcpheli ilan:** model bu ilan\u0131 SAHTE olarak s\u0131n\u0131fland\u0131rd\u0131.", icon="\u26a0\ufe0f")
    else:
        st.success("**G\u00fcvenilir g\u00f6r\u00fcn\u00fcyor:** model bu ilan\u0131 GER\u00c7EK olarak s\u0131n\u0131fland\u0131rd\u0131.", icon="\u2705")

    # Iki ozet kutusu yan yana
    col1, col2 = st.columns(2)
    col1.metric("Sahte olas\u0131l\u0131\u011f\u0131", f"%{fake_prob * 100:.1f}", border=True)
    col2.metric("Ger\u00e7ek olas\u0131l\u0131\u011f\u0131", f"%{(1 - fake_prob) * 100:.1f}", border=True)

    # Sahte olma ihtimali cubugu
    st.progress(fake_prob, text="Risk seviyesi")
    # Eski kayitlarda esik yok (bos); onlar 0.5 ile verilmisti
    threshold = record.get("threshold") or 0.5
    # Kararin nedeni: olasilik esikten buyukse sahte, degilse gercek
    relation = ">" if is_fake else "\u2264"
    verdict = "SAHTE" if is_fake else "GER\u00c7EK"
    st.caption(
        f"Sahte olas\u0131l\u0131\u011f\u0131 %{fake_prob * 100:.0f} {relation} e\u015fik %{threshold * 100:.0f} "
        f"oldu\u011fu i\u00e7in ilan {verdict} say\u0131ld\u0131."
    )
    st.caption(f"Kullan\u0131lan model: {record['model_name']} \u00b7 Karar e\u015fi\u011fi: {threshold:.2f}".replace(".", ","))


def show_explanation(record):
    """Modelin karari hangi kelime ve ozelliklere dayanarak verdigini gosterir."""
    with st.expander("Model bu karar\u0131 neden verdi?", expanded=True):
        effects = explain(record)
        if not effects:
            st.caption("Tek bir kelime karar\u0131 belirgin bi\u00e7imde de\u011fi\u015ftirmiyor.")
            return
        table = pd.DataFrame(effects, columns=["\u00d6zellik", "Etki (puan)"])
        table["Etki (puan)"] = (table["Etki (puan)"] * 100).round(1)
        # Pozitif cubuk: sahte yonune iter, negatif: gercek yonune iter
        horizontal_bar(table.set_index("\u00d6zellik")["Etki (puan)"], signed=True)
        st.caption(
            "Her \u00e7ubuk, o kelime ya da \u00f6zellik ilandan \u00e7\u0131kar\u0131ld\u0131\u011f\u0131nda sahte olas\u0131l\u0131\u011f\u0131n\u0131n "
            "ka\u00e7 puan de\u011fi\u015fece\u011fini g\u00f6sterir. Pozitif: ilan\u0131 sahte y\u00f6n\u00fcne iter, "
            "negatif: ger\u00e7ek y\u00f6n\u00fcne iter. Yakla\u015f\u0131k bir a\u00e7\u0131klamad\u0131r."
        )


def show_signals(record):
    """Ilandaki dikkat ceken yapisal isaretleri listeler (modelden bagimsiz kontrol)."""
    signals = []
    if not record["has_logo"]:
        signals.append("\u015eirket logosu yok")
    if not record["has_questions"]:
        signals.append("Ba\u015fvuru sorusu yok")
    if not record["company_profile"].strip():
        signals.append("\u015eirket profili bo\u015f")
    if not record["requirements"].strip():
        signals.append("Gereksinimler belirtilmemi\u015f")

    if signals:
        st.caption("Dikkat edilmesi gereken i\u015faretler: " + " \u00b7 ".join(signals))
