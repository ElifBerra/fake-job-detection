"""
Model servisi: egitilmis modelleri yukler ve tahmin yapar.
Arayuz kodu ile makine ogrenmesi kodu birbirinden ayri tutulur.
"""

from pathlib import Path

import joblib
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


@st.cache_resource  # Modeller bir kez yuklenir, her tiklamada tekrar yuklenmez
def load_models():
    """TF-IDF donusturucuyu ve uc siniflandirma modelini yukler."""
    tfidf = joblib.load(MODEL_DIR / "tfidf.pkl")
    models = {name: joblib.load(MODEL_DIR / file) for name, file in MODEL_FILES.items()}
    return tfidf, models


def predict(record):
    """
    Bir ilanin sahte olup olmadigini tahmin eder.
    Donus: (tahmin, sahte_olasiligi)  tahmin: 0 = gercek, 1 = sahte
    """
    tfidf, models = load_models()

    # Metin, egitimdeki sutunlarla ve ayni sirayla birlestirilir
    columns = ["title", "company_profile", "description", "requirements", "benefits"]
    text = " ".join(remove_html(record[c]) for c in columns).strip()

    # Metin -> TF-IDF sayisal vektoru
    x_text = tfidf.transform([text])
    # Yapisal ozellikler, egitimdeki sirayla
    x_struct = csr_matrix([[record["telecommuting"], record["has_logo"], record["has_questions"]]])
    # Iki parca yan yana birlestirilir
    x = hstack([x_text, x_struct])

    model = models[record["model_name"]]
    prediction = int(model.predict(x)[0])
    fake_prob = float(model.predict_proba(x)[0][1])
    return prediction, fake_prob
