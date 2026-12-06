"""
Adım 4: Özellik Mühendisliği
- TF-IDF (metin)
- Yapısal özellikler (logo, soru, uzaktan çalışma)
- Eğitim/test bölme
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from scipy.sparse import hstack, csr_matrix
import joblib
import os

os.makedirs("outputs/models", exist_ok=True)

STRUCT_COLS = ['telecommuting', 'has_company_logo', 'has_questions']


def build_features(save=True):
    df = pd.read_csv("data/balanced.csv")
    print(f"Dengeli veri: {len(df)} satır ({df['fraudulent'].sum()} sahte, {(df['fraudulent']==0).sum()} gerçek)")

    X_text = df['text'].fillna('')
    y = df['fraudulent']

    # TF-IDF
    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2
    )
    X_tfidf = tfidf.fit_transform(X_text)
    print(f"TF-IDF matrisi: {X_tfidf.shape}")

    # Yapısal özellikler
    struct_data = df[STRUCT_COLS].fillna(0).values
    X_struct = csr_matrix(struct_data)

    # Birleştir
    X = hstack([X_tfidf, X_struct])
    print(f"Birleşik özellik matrisi: {X.shape}")

    # Eğitim / Test bölme
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nEğitim seti : {X_train.shape[0]} örnek")
    print(f"Test seti   : {X_test.shape[0]} örnek")

    if save:
        joblib.dump(tfidf,   "outputs/models/tfidf.pkl")
        joblib.dump(X_train, "outputs/models/X_train.pkl")
        joblib.dump(X_test,  "outputs/models/X_test.pkl")
        joblib.dump(y_train, "outputs/models/y_train.pkl")
        joblib.dump(y_test,  "outputs/models/y_test.pkl")
        print("\nKaydedildi: outputs/models/")

    return X_train, X_test, y_train, y_test, tfidf


if __name__ == "__main__":
    build_features()
