"""
Grafik yardimcilari.
Streamlit'in hazir grafikleri fare tekeriyle yakinlasir; sayfa kaydirilirken
grafik bozulur. Burada ayni grafikler yakinlastirma kapali (altair) cizilir.

BU DOSYADA NE VAR: grouped_bar (gruplu cubuk), horizontal_bar (yatay cubuk), lines (cizgi). Uc fonksiyon da Altair ile cizilir.
"""

import altair as alt
import streamlit as st

# Tum grafiklerde kullanilan sabit yukseklik (piksel)
CHART_HEIGHT = 300


def grouped_bar(wide):
    """
    Gruplu cubuk grafik. wide: satirlar yatay eksendeki gruplar (sirasi korunur),
    sutunlar renklerle gosterilen seriler.
    """
    # Tabloyu "uzun" bicime cevirir: her satir bir (grup, seri, deger) uclusu
    long = wide.rename_axis("grup").reset_index().melt(id_vars="grup", var_name="seri", value_name="deger")
    chart = (
        alt.Chart(long, height=CHART_HEIGHT)
        .mark_bar()
        .encode(
            # Yatay eksen: gruplar, tablodaki sirayla
            x=alt.X("grup:N", sort=list(wide.index), title=None, axis=alt.Axis(labelAngle=0)),
            # Ayni grubun serileri yan yana durur
            xOffset=alt.XOffset("seri:N"),
            y=alt.Y("deger:Q", title=None),
            color=alt.Color("seri:N", title=None),
            tooltip=["grup", "seri", "deger"],
        )
    )
    st.altair_chart(chart, width="stretch")


def horizontal_bar(series, signed=False):
    """
    Yatay cubuk grafik, en buyuk deger ustte. signed=True ise pozitif ve negatif
    degerler farkli renkte (kirmizi / mavi) gosterilir.
    """
    data = series.rename("deger").rename_axis("ad").reset_index()
    # Renk: signed ise degerin isaretine gore, degilse hep mavi
    color = (
        alt.condition(alt.datum.deger > 0, alt.value("#d1495b"), alt.value("#2e6fb7"))
        if signed else alt.value("#2e6fb7")
    )
    chart = (
        # Yukseklik cubuk sayisina gore ayarlanir
        alt.Chart(data, height=max(80, 28 * len(data)))
        .mark_bar()
        .encode(
            y=alt.Y("ad:N", sort="-x", title=None),
            x=alt.X("deger:Q", title=None),
            color=color,
            tooltip=["ad", "deger"],
        )
    )
    st.altair_chart(chart, width="stretch")


def lines(wide, x_title):
    """Cizgi grafik. wide: indeks yatay eksen, sutunlar cizgiler."""
    long = wide.rename_axis("x").reset_index().melt(id_vars="x", var_name="seri", value_name="deger")
    chart = (
        alt.Chart(long, height=CHART_HEIGHT)
        .mark_line(point=True)
        .encode(
            x=alt.X("x:Q", title=x_title),
            # Dikey eksen 0-1 arasi sabit: precision / recall / F1 hep bu aralikta
            y=alt.Y("deger:Q", title=None, scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("seri:N", title=None),
            tooltip=["x", "seri", "deger"],
        )
    )
    st.altair_chart(chart, width="stretch")
