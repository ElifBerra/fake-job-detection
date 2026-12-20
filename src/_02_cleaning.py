"""
Adim 2: Veri Temizleme
- HTML kalintilarini temizle (ilan metinleri bazen HTML etiketleri iceriyor)
- Tekrar eden ilanlari kaldir
- Asiri kisa/uzun ilanlari (outlier) cikar
- Metin sutunlarini tek bir 'text' sutununda birlestir
- Undersampling: sinif dengesizligini gidermek icin
  sahte ilan sayisi kadar gercek ilan al

BU DOSYADA NE VAR (sunumda soru gelirse):
- remove_html        : HTML etiketlerini ve fazla bosluklari temizler
- clean_text         : remove_html'i bes metin sutununa uygular
- combine_text       : bes metin sutununu tek 'text' sutununda birlestirir
- remove_duplicates  : metni birebir ayni olan tekrar ilanlari cikarir
- remove_outliers    : cok kisa / cok uzun ilanlari cikarir (alt %1, ust %1)
- undersample        : sahte sayisi kadar gercek ilan secer (dengeli veri)
- clean_pipeline     : hepsini sirayla calistirir, data/cleaned_full.csv ve data/balanced.csv yazar

BOS DEGERLER NEDEN SILINMEDI YA DA DOLDURULMADI?
- Bos metin alani silinmez, bos yaziyla ('') degistirilir. Cunku "bos olmak" bilgi tasir:
  ham veride sahte ilanlarin %67.8'inde sirket profili yok, gercek ilanlarda sadece %16.0.
- Bos satirlari silseydik sahte ilanlarin cogunu kaybederdik: temiz veride 672 sahte ilanin
  496'sinda en az bir metin alani bos.
- Ortalama/ortanca ile doldurmak metinde anlamsizdir (ortalama kelime olmaz); bos yazi "hic kelime yok" demektir.
- Sayisal sutunlarda (logo, soru, uzaktan calisma) zaten bos deger yok. location, department,
  salary_range gibi sutunlar modele hic girmez (salary_range %84 bos).

TEMIZLIK NEYE GORE YAPILDI? Yalnizca ilan metnine ve metin uzunluguna gore; etikete (sahte/gercek) bakilmaz.
Temizlik BUTUN veriye uygulanir, egitim/test ayrimindan once. Bu bir sizinti degildir: cikarilan
ilanlar etikete gore degil, kopya ve uzunluk kuralina gore secilir.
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
    # subset='text': ayni metin farkli job_id ile tekrar edebilir; tekrarlar egitim ve teste dagilirsa test sonucu sisebilir.
    # keep='first': ilk gorulen kalir.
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
    # 0.01 ve 0.99: en kisa %1 ve en uzun %1 atilir. Basit ve yaygin bir uc deger kurali; dagilimin seklinden bagimsizdir.
    # Cok kisa ilanlarda ogrenecek bilgi yok, cok uzunlar genelde bozuk/kopya metin. %1 elle secildi, ayarlanmadi.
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
    # Sahte ilanlarin TAMAMI alinir (672); gercekler bu sayiya indirilir (undersampling).
    # Bedel: ~14.200 gercek ilan egitime girmez.
    fake = df[df['fraudulent'] == 1]              # Tum sahte ilanlar
    n_fake = len(fake)
    # Gercek ilanlardan rastgele n_fake kadar sec
    # random_state=42: sabit tohum; her calistirmada ayni rastgele secim/sonuc cikar (tekrarlanabilirlik). 42'nin ozel bir anlami yok, yazilimda yaygin bir gelenek; ayarlanarak secilmedi.
    real = df[df['fraudulent'] == 0].sample(n=n_fake, random_state=random_state)
    # Ikisini birlestir ve karistir
    # frac=1: tum satirlari karistirir (once sahteler sonra gercekler gelmesin).
    # random_state=42: sabit tohum; her calistirmada ayni rastgele secim/sonuc cikar (tekrarlanabilirlik). 42'nin ozel bir anlami yok, yazilimda yaygin bir gelenek; ayarlanarak secilmedi.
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
