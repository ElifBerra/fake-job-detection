"""
Adım 4: Özellik Mühendisliği (Feature Engineering)
Makine öğrenmesi modelleri sayısal verilerle çalışır.
Bu adımda metin ve yapısal verileri sayısal özelliklere dönüştürüyoruz:

1. TF-IDF (Term Frequency - Inverse Document Frequency):
   - Her kelimenin bir ilandaki önem ağırlığını hesaplar
   - Çok yaygın kelimeler (the, and...) düşük ağırlık alır
   - Ayırt edici kelimeler yüksek ağırlık alır

2. Yapısal özellikler:
   - has_company_logo: Şirket logosu var mı? (0/1)
   - has_questions: Başvuru soruları var mı? (0/1)
   - telecommuting: Uzaktan çalışma var mı? (0/1)
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from scipy.sparse import hstack, csr_matrix  # Seyrek matris işlemleri
import joblib   # Model ve veri kaydetme/yükleme
import os

os.makedirs("outputs/models", exist_ok=True)

# Modele eklenecek yapısal (ikili) özellikler
STRUCT_COLS = ['telecommuting', 'has_company_logo', 'has_questions']


def build_features(save=True):
    """
    Dengeli veri setinden özellik matrisi oluşturur ve
    eğitim/test setlerine böler.
    """
    # Undersampling sonrası dengeli veriyi yükle
    df = pd.read_csv("data/balanced.csv")
    print(f"Dengeli veri: {len(df)} satır ({df['fraudulent'].sum()} sahte, {(df['fraudulent']==0).sum()} gerçek)")

    X_text = df['text'].fillna('')  # Boş metinleri boş string yap
    y = df['fraudulent']            # Hedef değişken (0=gerçek, 1=sahte)

    # --- TF-IDF Vektörleştirme ---
    tfidf = TfidfVectorizer(
        max_features=5000,      # En sık geçen 5000 kelime/kelime çifti
        ngram_range=(1, 2),     # Tekli ve ikili kelime grupları (unigram + bigram)
        sublinear_tf=True,      # TF değerlerine log uygula — aşırı baskınlığı azaltır
        min_df=2                # En az 2 ilanda geçen kelimeleri al
    )
    X_tfidf = tfidf.fit_transform(X_text)  # Metin → sayısal matris
    print(f"TF-IDF matrisi: {X_tfidf.shape}")  # (ilan sayısı, 5000)

    # --- Yapısal Özellikler ---
    # Bu 3 ikili özelliği seyrek matrise çevirip TF-IDF ile birleştireceğiz
    struct_data = df[STRUCT_COLS].fillna(0).values
    X_struct = csr_matrix(struct_data)

    # --- Özellikleri Birleştir ---
    # hstack: sütunları yan yana koyar → (n_ilan, 5003) boyutlu matris
    X = hstack([X_tfidf, X_struct])
    print(f"Birleşik özellik matrisi: {X.shape}")

    # --- Eğitim / Test Bölme ---
    # %80 eğitim, %20 test | stratify: sınıf oranını korur
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nEğitim seti : {X_train.shape[0]} örnek")
    print(f"Test seti   : {X_test.shape[0]} örnek")

    if save:
        # TF-IDF modelini ve veri setlerini kaydet — sonraki adımlarda kullanılacak
        joblib.dump(tfidf,   "outputs/models/tfidf.pkl")
        joblib.dump(X_train, "outputs/models/X_train.pkl")
        joblib.dump(X_test,  "outputs/models/X_test.pkl")
        joblib.dump(y_train, "outputs/models/y_train.pkl")
        joblib.dump(y_test,  "outputs/models/y_test.pkl")
        print("\nKaydedildi: outputs/models/")

    return X_train, X_test, y_train, y_test, tfidf


if __name__ == "__main__":
    build_features()
