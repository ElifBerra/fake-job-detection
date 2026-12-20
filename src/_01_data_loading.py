"""
Adim 1: Veri Yukleme ve Ilk Inceleme
Ham veriyi yukler, temel istatistikleri ve eksik degerleri raporlar.

BU DOSYADA NE VAR: load_data (CSV'yi okur), report (boyut, sinif dagilimi, eksik deger, veri tipi raporu).
Ham veri: 17.880 ilan, 18 sutun, %4.8'i sahte.
"""

import pandas as pd

# CSV dosyasinin yolu - data/ klasorunde bulunuyor
DATA_PATH = "data/fake_job_postings.csv"


def load_data():
    """Ham CSV dosyasini okuyup tablo (DataFrame) olarak dondurur."""
    # pandas ile CSV dosyasini okuyoruz
    # Veri seti: 17.880 is ilani, 18 sutun
    df = pd.read_csv(DATA_PATH)
    return df


def report(df):
    """Verinin boyutunu, sinif dagilimini, eksik degerlerini ve veri tiplerini yazdirir."""
    # Baslik cizgisi
    print("=" * 60)
    print("VERI SETI GENEL BILGI")
    print("=" * 60)

    # Kac satir ve sutun oldugunu yazdiriyoruz
    print(f"Boyut           : {df.shape[0]} satir, {df.shape[1]} sutun")
    print(f"\nSutunlar        : {list(df.columns)}")

    # fraudulent sutunu: 0 = gercek ilan, 1 = sahte ilan
    print("\n--- Sinif Dagilimi ---")
    counts = df['fraudulent'].value_counts()
    total = len(df)
    print(f"Gercek ilan (0) : {counts[0]:>6}  ({counts[0]/total*100:.1f}%)")
    print(f"Sahte  ilan (1) : {counts[1]:>6}  ({counts[1]/total*100:.1f}%)")

    # Hangi sutunlarda eksik veri var? Eksik orani yuksek sutunlar temizlikte oncelikli
    print("\n--- Eksik Degerler ---")
    missing = df.isnull().sum()
    missing_pct = (missing / total * 100).round(1)
    missing_df = pd.DataFrame({'Eksik Sayi': missing, 'Eksik %': missing_pct})
    # Yalnizca eksik deger iceren sutunlari buyukten kucuge sirala
    missing_df = missing_df[missing_df['Eksik Sayi'] > 0].sort_values('Eksik %', ascending=False)
    print(missing_df.to_string())

    # Her sutunun veri tipi: object = metin, int64 = tam sayi
    print("\n--- Veri Tipleri ---")
    print(df.dtypes)

    # Verinin nasil gorundugunuu gormek icin ilk 3 satiri yazdiriyoruz
    print("\n--- Ilk 3 Satir ---")
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 120)
    print(df.head(3).to_string())


# Dosya dogrudan calistirilirsa: veriyi yukle ve raporu yazdir
if __name__ == "__main__":
    df = load_data()
    report(df)
