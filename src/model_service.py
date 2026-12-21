"""
Model servisi: egitilmis modelleri yukler, tahmin yapar ve karari aciklar.
Arayuz kodu ile makine ogrenmesi kodu birbirinden ayri tutulur.

BU DOSYADA NE VAR:
- load_models : egitilmis TF-IDF ve 3 modeli diskten bir kez yukler
- _features   : kullanicinin girdigi ilani modelin bekledigi sayisal satira cevirir (egitimdeki ayni islemler)
- best_thresholds : her model icin F1'i en yuksek karar esigini okur
- predict     : (tahmin, sahte olasiligi) dondurur; karar esigi ayarlanabilir (varsayilan 0.5)
- explain     : her kelimeyi tek tek kapatip karara etkisini olcer (occlusion)
Internet gerekmez: modeller outputs/models/ icindeki dosyalardan yuklenir.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from scipy.sparse import csr_matrix, hstack

# Egitimde kullanilan temizleme fonksiyonunun aynisi kullanilir
from src._02_cleaning import remove_html

MODEL_DIR = Path(__file__).resolve().parent.parent / "outputs" / "models"

# Arayuzde gorunen model adi -> kaydedilen dosya adi
MODEL_FILES = {
    "Random Forest": "random_forest.pkl",
    "Lojistik Regresyon": "lojistik_regresyon.pkl",
    "Naive Bayes": "naive_bayes.pkl",
}

# Yapisal ozelliklerin egitimdeki sirasi ve arayuzdeki adlari
STRUCT_FIELDS = [
    ("telecommuting", "Uzaktan \u00e7al\u0131\u015fma"),
    ("has_logo", "\u015eirket logosu"),
    ("has_questions", "Ba\u015fvuru sorular\u0131"),
]


@st.cache_resource  # Modeller bir kez yuklenir, her tiklamada tekrar yuklenmez
def load_models():
    """TF-IDF donusturucuyu ve uc siniflandirma modelini yukler."""
    tfidf = joblib.load(MODEL_DIR / "tfidf.pkl")
    models = {name: joblib.load(MODEL_DIR / file) for name, file in MODEL_FILES.items()}
    return tfidf, models


def _features(record, tfidf):
    """Ilan kaydini modelin bekledigi tek satirlik sayisal matrise cevirir."""
    # Metin, egitimdeki sutunlarla ve ayni sirayla birlestirilir
    columns = ["title", "company_profile", "description", "requirements", "benefits"]
    text = " ".join(remove_html(record[c]) for c in columns).strip()

    # Metin -> TF-IDF sayisal vektoru
    x_text = tfidf.transform([text])
    # Yapisal ozellikler, egitimdeki sirayla
    x_struct = csr_matrix([[record[key] for key, _ in STRUCT_FIELDS]])
    # Iki parca yan yana birlestirilir
    return hstack([x_text, x_struct]).tocsr()


def best_thresholds():
    """
    Her model icin F1'i en yuksek karar esigini dondurur: {model adi: esik}.
    Degerler 07. adimin esik analizinden (gercek dagilim testi) okunur; dosya yoksa bos sozluk doner.
    NOT: bu esikler test seti uzerinde secildi, bu yuzden getirisi biraz iyimser olabilir.
    """
    path = MODEL_DIR.parent / "evaluation_info.json"
    if not path.exists():
        return {}
    tables = json.loads(path.read_text(encoding="utf-8"))["thresholds"]
    return {name: max(rows, key=lambda row: row["f1"])["threshold"] for name, rows in tables.items()}


def predict(record):
    """
    Bir ilanin sahte olup olmadigini tahmin eder.
    Donus: (tahmin, sahte_olasiligi)  tahmin: 0 = gercek, 1 = sahte
    Karar esigi record["threshold"] alanindadir (yoksa 0.5).
    """
    tfidf, models = load_models()
    x = _features(record, tfidf)
    model = models[record["model_name"]]
    fake_prob = float(model.predict_proba(x)[0][1])
    # Sahte demek icin olasilik esikten BUYUK olmali. 0.5 esiginde sonuc model.predict ile aynidir.
    threshold = record.get("threshold", 0.5)
    prediction = int(fake_prob > threshold)
    return prediction, fake_prob


# top_n=8: grafikte en etkili 8 oge gosterilir (okunabilirlik).
def explain(record, top_n=8):
    """
    Karari aciklar: her kelime/ozellik tek tek "kapatilinca" sahte olasiligi
    ne kadar degisir? (occlusion yontemi, her uc modelle de calisir)
    Donus: [(ad, etki)]  etki > 0 : sahte yonune, etki < 0 : gercek yonune iter
    """
    tfidf, models = load_models()
    model = models[record["model_name"]]
    x = _features(record, tfidf).toarray()[0]
    n_words = len(tfidf.get_feature_names_out())
    base = model.predict_proba([x])[0][1]

    # Ilanda gecen kelimeler (TF-IDF degeri sifirdan buyuk) + 3 yapisal ozellik
    present = np.flatnonzero(x[:n_words])
    candidates = list(present) + list(range(n_words, n_words + len(STRUCT_FIELDS)))

    # Her aday icin bir kopya satir: kelime sifirlanir, yapisal ozellik tersine cevrilir
    variants = np.tile(x, (len(candidates), 1))
    for row, col in enumerate(candidates):
        variants[row, col] = 1 - x[col] if col >= n_words else 0.0
    # Tum kopyalar tek seferde tahmin edilir (hizli)
    changed = model.predict_proba(variants)[:, 1]

    names = tfidf.get_feature_names_out()
    # Yapisal ozellik etiketine mevcut degeri eklenir: "Sirket logosu: yok"
    labels = [
        names[c] if c < n_words else f"{STRUCT_FIELDS[c - n_words][1]}: {'var' if x[c] else 'yok'}"
        for c in candidates
    ]
    effects = base - changed          # kapatinca dusuyorsa o oge sahte yonunde itiyordu
    order = np.argsort(-np.abs(effects))[:top_n]
    # 1e-9: pratikte sifir olan etkileri eler.
    return [(labels[i], float(effects[i])) for i in order if abs(effects[i]) > 1e-9]
