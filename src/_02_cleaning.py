"""
Adım 2: Veri Temizleme
- HTML kalıntılarını temizle (ilan metinleri bazen HTML etiketleri içeriyor)
- Tekrar eden ilanları kaldır
- Aşırı kısa/uzun ilanları (outlier) çıkar
- Metin sütunlarını tek bir 'text' sütununda birleştir
- Undersampling: sınıf dengesizliğini gidermek için
  sahte ilan sayısı kadar gerçek ilan al
"""

import pandas as pd
import numpy as np
import re
from bs4 import BeautifulSoup  # HTML temizleme kütüphanesi

DATA_PATH = "data/fake_job_postings.csv"

# Metin içeren sütunlar — hepsi temizlenecek
TEXT_COLS = ['title', 'company_profile', 'description', 'requirements', 'benefits']


def remove_html(text):
    """Verilen metinden HTML etiketlerini ve fazla boşlukları temizler."""
    if pd.isna(text):
        return ""  # Eksik değer varsa boş string döndür
    # BeautifulSoup: HTML'i parse edip sadece görünür metni alıyoruz
    soup = BeautifulSoup(str(text), "lxml")
    clean = soup.get_text(separator=" ")
    # Birden fazla boşluğu tek boşluğa indirge
    clean = re.sub(r'\s+', ' ', clean).strip()
    return clean


def clean_text(df):
    """Tüm metin sütunlarına HTML temizleme uygular."""
    for col in TEXT_COLS:
        if col in df.columns:
            df[col] = df[col].apply(remove_html)
    return df


def combine_text(df):
    """
    Tüm metin sütunlarını tek bir 'text' sütununda birleştirir.
    Bu sütun TF-IDF ve modeller tarafından kullanılacak.
    """
    df['text'] = (
        df['title'].fillna('') + ' ' +
        df['company_profile'].fillna('') + ' ' +
        df['description'].fillna('') + ' ' +
        df['requirements'].fillna('') + ' ' +
        df['benefits'].fillna('')
    )
    df['text'] = df['text'].str.strip()
    return df


def remove_duplicates(df):
    """Tamamen aynı metne sahip yinelenen ilanları kaldırır."""
    before = len(df)
    # text sütununa göre tekrar edenleri at, ilk karşılaşılanı tut
    df = df.drop_duplicates(subset='text', keep='first')
    after = len(df)
    print(f"Duplicate kaldırıldı: {before - after} satır")
    return df


def remove_outliers(df):
    """
    Metin uzunluğu açısından aykırı (outlier) ilanları kaldırır.
    Alt %1 ve üst %99 dışındaki ilanlar çok kısa ya da anlamsız derecede uzun.
    """
    df['text_len'] = df['text'].str.len()
    q_low  = df['text_len'].quantile(0.01)   # En kısa %1'lik dilim
    q_high = df['text_len'].quantile(0.99)   # En uzun %1'lik dilim
    before = len(df)
    df = df[(df['text_len'] >= q_low) & (df['text_len'] <= q_high)]
    print(f"Outlier (metin uzunluğu) kaldırıldı: {before - len(df)} satır")
    df = df.drop(columns=['text_len'])  # Yardımcı sütunu kaldır
    return df


def undersample(df, random_state=42):
    """
    Sınıf dengesizliğini gidermek için undersampling uygular.
    Veri setinde ~%95 gerçek, ~%5 sahte ilan var.
    Hoca'nın önerisi: sahte ilan sayısı kadar gerçek ilan al → dengeli veri.
    random_state=42: her çalıştırmada aynı sonucu garantiler (tekrarlanabilirlik)
    """
    fake = df[df['fraudulent'] == 1]              # Tüm sahte ilanlar
    n_fake = len(fake)
    # Gerçek ilanlardan rastgele n_fake kadar seç
    real = df[df['fraudulent'] == 0].sample(n=n_fake, random_state=random_state)
    # İkisini birleştir ve karıştır
    balanced = pd.concat([fake, real]).sample(frac=1, random_state=random_state).reset_index(drop=True)
    print(f"\nUndersampling sonrası:")
    print(f"  Sahte  ilan (1): {n_fake}")
    print(f"  Gerçek ilan (0): {n_fake}")
    print(f"  Toplam         : {len(balanced)}")
    return balanced


def clean_pipeline(save=True):
    """Tüm temizlik adımlarını sırayla uygular ve sonuçları kaydeder."""
    df = pd.read_csv(DATA_PATH)
    print(f"Ham veri: {len(df)} satır")

    df = clean_text(df)        # HTML temizle
    df = combine_text(df)      # Metinleri birleştir
    df = remove_duplicates(df) # Tekrarları kaldır
    df = remove_outliers(df)   # Aykırı değerleri çıkar

    print(f"\nTemizlik sonrası: {len(df)} satır")
    print(f"  Sahte  ilan (1): {df['fraudulent'].sum()}")
    print(f"  Gerçek ilan (0): {(df['fraudulent'] == 0).sum()}")

    # Undersampling ile dengeli veri oluştur
    balanced = undersample(df)

    if save:
        # Tam temiz veri (kümeleme için kullanılacak)
        df.to_csv("data/cleaned_full.csv", index=False)
        # Dengeli veri (model eğitimi için kullanılacak)
        balanced.to_csv("data/balanced.csv", index=False)
        print("\nKaydedildi: data/cleaned_full.csv ve data/balanced.csv")

    return df, balanced


if __name__ == "__main__":
    clean_pipeline()
