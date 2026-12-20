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

Veri sizintisi (data leakage) onlemi:
Once egitim/test bolunur, TF-IDF SADECE egitim metinlerinden ogrenilir.
Test ilanlari kelime dagarcigini ve IDF agirliklarini etkilemez.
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

# TF-IDF ayarlari tek yerde durur, kontrol adimi da ayni ayarlari kullanir
TFIDF_PARAMS = dict(
    max_features=5000,      # En sik gecen 5000 kelime/kelime cifti
    ngram_range=(1, 2),     # Tekli ve ikili kelime gruplari (unigram + bigram)
    sublinear_tf=True,      # TF degerlerine log uygula - asiri baskinligi azaltir
    min_df=2,               # En az 2 ilanda gecen kelimeleri al
)


def split_data(df):
    """Dengeli veriyi %80 egitim, %20 test olarak boler (stratify: sinif orani korunur)."""
    return train_test_split(
        df, test_size=0.2, random_state=42, stratify=df['fraudulent']
    )


def to_matrix(df, tfidf):
    """Ilanlari TF-IDF + yapisal ozelliklerden olusan tek matrise cevirir."""
    x_tfidf = tfidf.transform(df['text'].fillna(''))
    x_struct = csr_matrix(df[STRUCT_COLS].fillna(0).values)
    # hstack: sutunlari yan yana koyar -> (n_ilan, 5003) boyutlu matris
    return hstack([x_tfidf, x_struct]).tocsr()


def build_features(save=True):
    """
    Dengeli veri setinden ozellik matrisi olusturur ve
    egitim/test setlerine boler.
    """
    # Undersampling sonrasi dengeli veriyi yukle
    df = pd.read_csv("data/balanced.csv")
    print(f"Dengeli veri: {len(df)} satir ({df['fraudulent'].sum()} sahte, {(df['fraudulent']==0).sum()} gercek)")

    # --- Egitim / Test Bolme (ONCE bolunur) ---
    train_df, test_df = split_data(df)
    print(f"Egitim seti : {len(train_df)} ornek")
    print(f"Test seti   : {len(test_df)} ornek")

    # --- TF-IDF: sadece egitim metinlerinden ogrenilir ---
    tfidf = TfidfVectorizer(**TFIDF_PARAMS)
    tfidf.fit(train_df['text'].fillna(''))

    # Hem egitim hem test, egitimden ogrenilen kelime dagarcigiyla donusturulur
    X_train = to_matrix(train_df, tfidf)
    X_test = to_matrix(test_df, tfidf)
    y_train, y_test = train_df['fraudulent'], test_df['fraudulent']
    print(f"Ozellik matrisi: {X_train.shape} (egitim), {X_test.shape} (test)")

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
