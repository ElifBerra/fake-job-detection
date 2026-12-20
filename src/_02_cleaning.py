"""
Adim 2: Veri Temizleme
- HTML kalintilarini temizle (ilan metinleri bazen HTML etiketleri iceriyor)
- Tekrar eden ilanlari kaldir
- Asiri kisa/uzun ilanlari (outlier) cikar
- Metin sutunlarini tek bir 'text' sutununda birlestir
- Undersampling: sinif dengesizligini gidermek icin
  sahte ilan sayisi kadar gercek ilan al
"""

import pandas as pd
import re
from bs4 import BeautifulSoup  # HTML temizleme kutuphanesi

DATA_PATH = "data/fake_job_postings.csv"

# Metin iceren sutunlar - hepsi temizlenecek
TEXT_COLS = ['title', 'company_profile', 'description', 'requirements', 'benefits']


def remove_html(text):
    """Verilen metinden HTML etiketlerini ve fazla bosluklari temizler."""
    if pd.isna(text):
        return ""  # Eksik deger varsa bos string dondur
    # BeautifulSoup: HTML'i parse edip sadece gorunen metni aliyoruz
    soup = BeautifulSoup(str(text), "lxml")
    clean = soup.get_text(separator=" ")
    # Birden fazla boslugu tek bosluga indirge
    clean = re.sub(r'\s+', ' ', clean).strip()
    return clean


def clean_text(df):
    """Tum metin sutunlarina HTML temizleme uygular."""
    for col in TEXT_COLS:
        if col in df.columns:
            df[col] = df[col].apply(remove_html)
    return df


def combine_text(df):
    """
    Tum metin sutunlarini tek bir 'text' sutununda bilestirir.
    Bu sutun TF-IDF ve modeller tarafindan kullanilacak.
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
    """Tamamen ayni metne sahip yinelenen ilanlari kaldirir."""
    before = len(df)
    # text sutununa gore tekrar edenleri at, ilk karsilasilani tut
    df = df.drop_duplicates(subset='text', keep='first')
    after = len(df)
    print(f"Duplicate kaldirildi: {before - after} satir")
    return df


def remove_outliers(df):
    """
    Metin uzunlugu acisindan aykiri (outlier) ilanlari kaldirir.
    Alt %1 ve ust %99 disindaki ilanlar cok kisa ya da anlamsiz derecede uzun.
    """
    df['text_len'] = df['text'].str.len()
    q_low  = df['text_len'].quantile(0.01)   # En kisa %1'lik dilim
    q_high = df['text_len'].quantile(0.99)   # En uzun %1'lik dilim
    before = len(df)
    df = df[(df['text_len'] >= q_low) & (df['text_len'] <= q_high)]
    print(f"Outlier (metin uzunlugu) kaldirildi: {before - len(df)} satir")
    df = df.drop(columns=['text_len'])  # Yardimci sutunu kaldir
    return df


def undersample(df, random_state=42):
    """
    Sinif dengesizligini gidermek icin undersampling uygular.
    Veri setinde ~%95 gercek, ~%5 sahte ilan var.
    Yontem: sahte ilan sayisi kadar gercek ilan al -> dengeli veri.
    random_state=42: her calistirmada ayni sonucu garantiler (tekrarlanabilirlik)
    """
    fake = df[df['fraudulent'] == 1]              # Tum sahte ilanlar
    n_fake = len(fake)
    # Gercek ilanlardan rastgele n_fake kadar sec
    real = df[df['fraudulent'] == 0].sample(n=n_fake, random_state=random_state)
    # Ikisini birlestir ve karistir
    balanced = pd.concat([fake, real]).sample(frac=1, random_state=random_state).reset_index(drop=True)
    print("\nUndersampling sonrasi:")
    print(f"  Sahte  ilan (1): {n_fake}")
    print(f"  Gercek ilan (0): {n_fake}")
    print(f"  Toplam         : {len(balanced)}")
    return balanced


def clean_pipeline():
    """Tum temizlik adimlarini sirayla uygular ve sonuclari data/ klasorune kaydeder."""
    # Ham veriyi oku
    df = pd.read_csv(DATA_PATH)
    print(f"Ham veri: {len(df)} satir")

    df = clean_text(df)        # HTML temizle
    df = combine_text(df)      # Metinleri birlestir
    df = remove_duplicates(df) # Tekrarlari kaldir
    df = remove_outliers(df)   # Aykiri degerleri cikar

    print(f"\nTemizlik sonrasi: {len(df)} satir")
    print(f"  Sahte  ilan (1): {df['fraudulent'].sum()}")
    print(f"  Gercek ilan (0): {(df['fraudulent'] == 0).sum()}")

    # Undersampling ile dengeli veri olustur
    balanced = undersample(df)

    # Tam temiz veri (kumeleme ve test senaryolari icin kullanilacak)
    df.to_csv("data/cleaned_full.csv", index=False)
    # Dengeli veri (model egitimi icin kullanilacak)
    balanced.to_csv("data/balanced.csv", index=False)
    print("\nKaydedildi: data/cleaned_full.csv ve data/balanced.csv")


# Dosya dogrudan calistirilirsa tum temizlik adimlarini calistir
if __name__ == "__main__":
    clean_pipeline()
