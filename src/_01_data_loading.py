"""
Adım 1: Veri Yükleme ve İlk İnceleme
Ham veriyi yükler, temel istatistikleri ve eksik değerleri raporlar.
"""

import pandas as pd
import numpy as np

# CSV dosyasının yolu — data/ klasöründe bulunuyor
DATA_PATH = "data/fake_job_postings.csv"

def load_data():
    # pandas ile CSV dosyasını okuyoruz
    # Veri seti: 17.880 iş ilanı, 18 sütun
    df = pd.read_csv(DATA_PATH)
    return df

def report(df):
    print("=" * 60)
    print("VERİ SETİ GENEL BİLGİ")
    print("=" * 60)

    # Kaç satır ve sütun olduğunu yazdırıyoruz
    print(f"Boyut           : {df.shape[0]} satır, {df.shape[1]} sütun")
    print(f"\nSütunlar        : {list(df.columns)}")

    # fraudulent sütunu: 0 = gerçek ilan, 1 = sahte ilan
    print("\n--- Sınıf Dağılımı ---")
    counts = df['fraudulent'].value_counts()
    total = len(df)
    print(f"Gerçek ilan (0) : {counts[0]:>6}  ({counts[0]/total*100:.1f}%)")
    print(f"Sahte  ilan (1) : {counts[1]:>6}  ({counts[1]/total*100:.1f}%)")

    # Hangi sütunlarda eksik veri var? Eksik oranı yüksek sütunlar temizlikte öncelikli
    print("\n--- Eksik Değerler ---")
    missing = df.isnull().sum()
    missing_pct = (missing / total * 100).round(1)
    missing_df = pd.DataFrame({'Eksik Sayı': missing, 'Eksik %': missing_pct})
    # Yalnızca eksik değer içeren sütunları büyükten küçüğe sırala
    missing_df = missing_df[missing_df['Eksik Sayı'] > 0].sort_values('Eksik %', ascending=False)
    print(missing_df.to_string())

    # Her sütunun veri tipi: object = metin, int64 = tam sayı
    print("\n--- Veri Tipleri ---")
    print(df.dtypes)

    # Verinin nasıl göründüğünü görmek için ilk 3 satırı yazdırıyoruz
    print("\n--- İlk 3 Satır ---")
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 120)
    print(df.head(3).to_string())

if __name__ == "__main__":
    df = load_data()
    report(df)
