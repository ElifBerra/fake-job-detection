"""
Adım 2: Veri Temizleme
- HTML kalıntılarını temizle
- Bozuk karakterleri düzelt
- Tekrar eden ilanları kaldır
- Metin sütunlarını birleştir
- Undersampling: sahte sayısı kadar gerçek ilan al
"""

import pandas as pd
import numpy as np
import re
from bs4 import BeautifulSoup

DATA_PATH = "data/fake_job_postings.csv"
TEXT_COLS = ['title', 'company_profile', 'description', 'requirements', 'benefits']


def remove_html(text):
    if pd.isna(text):
        return ""
    soup = BeautifulSoup(str(text), "lxml")
    clean = soup.get_text(separator=" ")
    clean = re.sub(r'\s+', ' ', clean).strip()
    return clean


def clean_text(df):
    for col in TEXT_COLS:
        if col in df.columns:
            df[col] = df[col].apply(remove_html)
    return df


def combine_text(df):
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
    before = len(df)
    df = df.drop_duplicates(subset='text', keep='first')
    after = len(df)
    print(f"Duplicate kaldırıldı: {before - after} satır")
    return df


def remove_outliers(df):
    df['text_len'] = df['text'].str.len()
    q_low  = df['text_len'].quantile(0.01)
    q_high = df['text_len'].quantile(0.99)
    before = len(df)
    df = df[(df['text_len'] >= q_low) & (df['text_len'] <= q_high)]
    print(f"Outlier (metin uzunluğu) kaldırıldı: {before - len(df)} satır")
    df = df.drop(columns=['text_len'])
    return df


def undersample(df, random_state=42):
    fake = df[df['fraudulent'] == 1]
    n_fake = len(fake)
    real = df[df['fraudulent'] == 0].sample(n=n_fake, random_state=random_state)
    balanced = pd.concat([fake, real]).sample(frac=1, random_state=random_state).reset_index(drop=True)
    print(f"\nUndersampling sonrası:")
    print(f"  Sahte  ilan (1): {n_fake}")
    print(f"  Gerçek ilan (0): {n_fake}")
    print(f"  Toplam         : {len(balanced)}")
    return balanced


def clean_pipeline(save=True):
    df = pd.read_csv(DATA_PATH)
    print(f"Ham veri: {len(df)} satır")

    df = clean_text(df)
    df = combine_text(df)
    df = remove_duplicates(df)
    df = remove_outliers(df)

    print(f"\nTemizlik sonrası: {len(df)} satır")
    print(f"  Sahte  ilan (1): {df['fraudulent'].sum()}")
    print(f"  Gerçek ilan (0): {(df['fraudulent'] == 0).sum()}")

    balanced = undersample(df)

    if save:
        df.to_csv("data/cleaned_full.csv", index=False)
        balanced.to_csv("data/balanced.csv", index=False)
        print("\nKaydedildi: data/cleaned_full.csv ve data/balanced.csv")

    return df, balanced


if __name__ == "__main__":
    clean_pipeline()
