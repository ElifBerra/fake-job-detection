"""
Adim 4: Ozellik Muhendisligi (Feature Engineering)
Makine ogrenmesi modelleri sayisal verilerle calisir.
Bu adimda metin ve yapisal verileri sayisal ozelliklere donusturuyoruz:

1. TF-IDF (Term Frequency - Inverse Document Frequency):
   - Her kelimenin bir ilandaki onem agirligini hesaplar
   - Cok yaygin kelimeler (the, and...) dusuk agirlik alir
   - Ayirt edici kelimeler yuksek agirlik alir

2. Yapisal ozellikler:
   - has_company_logo: Sirket logosu var mi? (0/1)
   - has_questions: Basvuru sorulari var mi? (0/1)
   - telecommuting: Uzaktan calisma var mi? (0/1)
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from scipy.sparse import hstack, csr_matrix  # Seyrek matris islemleri
import joblib   # Model ve veri kaydetme/yukleme
import os

os.makedirs("outputs/models", exist_ok=True)

# Modele eklenecek yapisal (ikili) ozellikler
STRUCT_COLS = ['telecommuting', 'has_company_logo', 'has_questions']


def build_features(save=True):
    """
    Dengeli veri setinden ozellik matrisi olusturur ve
    egitim/test setlerine boler.
    """
    # Undersampling sonrasi dengeli veriyi yukle
    df = pd.read_csv("data/balanced.csv")
    print(f"Dengeli veri: {len(df)} satir ({df['fraudulent'].sum()} sahte, {(df['fraudulent']==0).sum()} gercek)")

    X_text = df['text'].fillna('')  # Bos metinleri bos string yap
    y = df['fraudulent']            # Hedef degisken (0=gercek, 1=sahte)

    # --- TF-IDF Vektorlestirme ---
    tfidf = TfidfVectorizer(
        max_features=5000,      # En sik gecen 5000 kelime/kelime cifti
        ngram_range=(1, 2),     # Tekli ve ikili kelime gruplari (unigram + bigram)
        sublinear_tf=True,      # TF degerlerine log uygula - asiri baskınligi azaltir
        min_df=2                # En az 2 ilande gecen kelimeleri al
    )
    X_tfidf = tfidf.fit_transform(X_text)  # Metin -> sayisal matris
    print(f"TF-IDF matrisi: {X_tfidf.shape}")  # (ilan sayisi, 5000)

    # --- Yapisal Ozellikler ---
    # Bu 3 ikili ozelligi seyrek matrise cevirip TF-IDF ile birlestireceğiz
    struct_data = df[STRUCT_COLS].fillna(0).values
    X_struct = csr_matrix(struct_data)

    # --- Ozellikleri Birlestir ---
    # hstack: sutunlari yan yana koyar -> (n_ilan, 5003) boyutlu matris
    X = hstack([X_tfidf, X_struct])
    print(f"Birlesik ozellik matrisi: {X.shape}")

    # --- Egitim / Test Bolme ---
    # %80 egitim, %20 test | stratify: sinif oranini korur
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nEgitim seti : {X_train.shape[0]} ornek")
    print(f"Test seti   : {X_test.shape[0]} ornek")

    if save:
        # TF-IDF modelini ve veri setlerini kaydet - sonraki adimlarda kullanilacak
        joblib.dump(tfidf,   "outputs/models/tfidf.pkl")
        joblib.dump(X_train, "outputs/models/X_train.pkl")
        joblib.dump(X_test,  "outputs/models/X_test.pkl")
        joblib.dump(y_train, "outputs/models/y_train.pkl")
        joblib.dump(y_test,  "outputs/models/y_test.pkl")
        print("\nKaydedildi: outputs/models/")

    return X_train, X_test, y_train, y_test, tfidf


if __name__ == "__main__":
    build_features()
