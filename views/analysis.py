"""
Sayfa 1: Yeni Analiz
Kullanici ilan bilgilerini girer, sonuc gosterilir ve gecmise kaydedilir.

BU DOSYADA NE VAR: ilan formu, hazir ornek dugmeleri, tahmin ve sonuc gosterimi, sonucu veritabanina kaydetme.
Tahmin src/model_service.py icindeki predict ile yapilir.
"""

import json
from pathlib import Path

import streamlit as st

from src.history_db import add_query, list_queries
from src.model_service import MODEL_FILES, best_thresholds, predict
from views.components import reset_analysis, show_explanation, show_result, show_signals

# Hazir ornek ilanlarin kayitli oldugu dosya
EXAMPLES_PATH = Path(__file__).resolve().parent.parent / "outputs" / "demo_examples.json"

# Form alanlarinin anahtarlari: sifirlaninca numara degisir, form bosalir
fid = st.session_state.get("form_id", 0)
# Metin kutulari ve acma/kapama dugmeleri (ornek yuklenirken ayri islenir)
TEXT_FIELDS = ["title", "location", "description", "company_profile", "requirements", "benefits"]
TOGGLE_FIELDS = ["has_logo", "has_questions", "telecommuting"]


def load_example(example):
    """Hazir ornegi form alanlarina yazar (dugmenin on_click islevi)."""
    # Her alanin degeri, ayni anahtarli form kutusuna yazilir
    for field in TEXT_FIELDS + TOGGLE_FIELDS:
        st.session_state[f"{field}_{fid}"] = example[field] if field in TEXT_FIELDS else bool(example[field])
    # Eski sonuc silinir, ornegin gercek etiketi bilgi notu olarak yazilir
    st.session_state.pop("last_id", None)
    true_class ="sahte" if example["true_class"] else "ger\u00e7ek"
    st.session_state["example_note"] = (
        f"**{example['label']}:** veri setinde bu ilan **{true_class}** olarak etiketli ve "
        f"e\u011fitimde kullan\u0131lmad\u0131. Random Forest sahte olas\u0131l\u0131\u011f\u0131: %{example['rf_prob'] * 100:.0f}."
    )


# Sayfa basligi ve uyari notu
st.title("\u0130lan Analizi")
st.caption(
    "\u0130lan bilgilerini girin. Modeller \u0130ngilizce ilanlarla e\u011fitildi\u011fi i\u00e7in "
    "metni \u0130ngilizce girmelisiniz."
)

# Hazir ornekler: veri setinden, egitimde kullanilmamis gercek ilanlar
if EXAMPLES_PATH.exists():
    examples = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))
    st.caption("Haz\u0131r \u00f6rnek ile doldur. S\u0131n\u0131rda \u00f6rnek: modelin karars\u0131z kald\u0131\u011f\u0131, sahte olas\u0131l\u0131\u011f\u0131 %50'ye en yak\u0131n iland\u0131r.")
    with st.container(horizontal=True):
        for example in examples:
            st.button(example["label"], on_click=load_example, args=(example,), key=f"ex_{example['label']}_{fid}")
    if "example_note" in st.session_state:
        st.info(st.session_state["example_note"])

# Form: butona basilana kadar sayfa yeniden calismaz
with st.form(f"analysis_form_{fid}"):
    # Baslik ve konum yan yana
    col1, col2 = st.columns(2)
    title = col1.text_input("\u0130\u015f ba\u015fl\u0131\u011f\u0131", placeholder="Software Engineer", key=f"title_{fid}")
    location = col2.text_input("Konum", placeholder="US, NY, New York", key=f"location_{fid}")

    # Aciklama zorunlu alan, digerleri bos birakilabilir
    # height=... : kutu yuksekligi (piksel); sadece gorunum.
    description = st.text_area("\u0130lan a\u00e7\u0131klamas\u0131 *", height=180, key=f"description_{fid}")

    # Sirket profili ve gereksinimler yan yana
    col3, col4 = st.columns(2)
    company_profile = col3.text_area("\u015eirket profili", height=110, key=f"company_profile_{fid}")
    requirements = col4.text_area("Gereksinimler", height=110, key=f"requirements_{fid}")
    benefits = st.text_area("Yan haklar", height=80, key=f"benefits_{fid}")

    # Yapisal ozellikler (evet / hayir); yatay dizilim dar ekranda alt satira gecer
    with st.container(horizontal=True):
        has_logo = st.toggle("\u015eirket logosu var", value=True, key=f"has_logo_{fid}")
        has_questions = st.toggle("Ba\u015fvuru sorular\u0131 var", key=f"has_questions_{fid}")
        telecommuting = st.toggle("Uzaktan \u00e7al\u0131\u015fma", key=f"telecommuting_{fid}")

    # Kullanilacak model ve gonder dugmesi
    model_name = st.selectbox("S\u0131n\u0131fland\u0131rma modeli", list(MODEL_FILES))
    # Karar esigi: sahte olasiligi bu degerden buyukse ilan "sahte" sayilir. Varsayilan 0.5.
    # Esik yukselince yanlis alarm azalir, kacan sahte artar (ayrinti: Model Performansi sayfasi).
    threshold = st.slider("Karar e\u015fi\u011fi", min_value=0.1, max_value=0.9, value=0.5, step=0.05, key=f"threshold_{fid}")
    # Her model icin F1'e gore en iyi esik (07. adimin sonuclarindan, gercek dagilim testi)
    best = best_thresholds()
    if best:
        hint = " \u00b7 ".join(f"{name} {value:.1f}".replace(".", ",") for name, value in best.items())
        st.caption(f"Varsay\u0131lan 0,5. F1'e g\u00f6re en iyi e\u015fikler (test setinde bulundu, biraz iyimser olabilir): {hint}")
    submitted = st.form_submit_button("Analiz et", type="primary", width="stretch")

# Gonder dugmesine basildiysa: kontrol et, tahmin yap, kaydet
if submitted:
    if not description.strip():
        st.warning("\u0130lan a\u00e7\u0131klamas\u0131 zorunludur.")
    else:
        # Girilen bilgiler tek bir sozlukte toplanir
        record = {
            "title": title.strip() or "Ba\u015fl\u0131ks\u0131z ilan",
            "location": location,
            "company_profile": company_profile,
            "description": description,
            "requirements": requirements,
            "benefits": benefits,
            "has_logo": int(has_logo),
            "has_questions": int(has_questions),
            "telecommuting": int(telecommuting),
            "model_name": model_name,
            "threshold": threshold,
        }
        # Model tahmini: 0 = gercek, 1 = sahte ve sahte olasiligi
        with st.spinner("\u0130lan analiz ediliyor..."):
            record["prediction"], record["fake_prob"] = predict(record)

        # Sonucu veritabanina kaydet
        st.session_state["last_id"] = add_query(record)
        # Sol menudeki "son sorgular" listesi guncellensin diye sayfa yenilenir
        st.rerun()

# En son yapilan analizin sonucunu formun altinda goster
last = next((q for q in list_queries() if q["id"] == st.session_state.get("last_id")), None)
if last:
    # Sonuc karti, yapisal isaretler ve aciklama grafigi
    st.subheader(f"Sonu\u00e7: {last['title']}")
    show_result(last)
    show_signals(last)
    show_explanation(last)
    # Sonucu kapatip bos forma donmek icin
    if st.button("Yeni analiz yap", width="stretch"):
        reset_analysis()
        st.rerun()
