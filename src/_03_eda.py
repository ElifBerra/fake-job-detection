"""
Adim 3: Kesifsel Veri Analizi (EDA - Exploratory Data Analysis)
Verinin yapisini gorsel olarak anlamak icin grafikler uretir:
- Sinif dagilimi (kac gercek, kac sahte)
- Eksik deger oranlari
- Metin uzunlugu dagilimi (sahte vs gercek)
- Yapisal ozellikler (logo, soru, uzaktan calisma)

BU DOSYADA NE VAR:
- plot_class_distribution    : sahte/gercek sayisi (01_class_distribution.png)
- plot_missing_heatmap       : sutunlardaki eksik deger orani (02_missing_values.png)
- plot_text_length           : metin uzunlugu dagilimi (03_text_length.png)
- plot_structural_features   : logo / soru / uzaktan calisma orani (04_structural_features.png)
- run_eda                    : hepsini temizlenmis veri (data/cleaned_full.csv) uzerinde calistirir
Bu adim modeli etkilemez; sadece veriyi anlamak ve sunumda gostermek icin grafik uretir.
Grafik sayilari (figsize, dpi, bins) yalnizca gorunumdur, sonucu degistirmez.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import os

# 'Agg' backend: ekran yokken (sunucu ortaminda) grafik kaydetmek icin
matplotlib.use('Agg')

FIGURES = "outputs/figures"
os.makedirs(FIGURES, exist_ok=True)  # Klasor yoksa olustur

# Metin ve yapisal sutunlar
TEXT_COLS   = ['title', 'company_profile', 'description', 'requirements', 'benefits']
STRUCT_COLS = ['telecommuting', 'has_company_logo', 'has_questions']


def plot_class_distribution(df):
    """
    Gercek ve sahte ilan sayilarini cubuk grafik olarak gosterir.
    Veri setindeki dengesizligi (imbalance) gorsellestirir.
    """
    counts = df['fraudulent'].value_counts().sort_index()
    labels = ['Gercek (0)', 'Sahte (1)']
    colors = ['#4C72B0', '#DD8452']

    _, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, counts.values, color=colors, edgecolor='white', linewidth=1.5)
    # Her cubugun ustune degeri yaz
    for bar, val in zip(bars, counts.values):
        # +50: yazi cubuga yapismasin diye 50 ilan yukseginde durur.
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                f'{val:,}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax.set_title('Sinif Dagilimi (Ham Veri)', fontsize=13, pad=12)
    ax.set_ylabel('Ilan Sayisi')
    # 1.15: cubugun ustundeki yaziya yer kalsin diye en buyuk degerin %15 ustune kadar cizilir.
    ax.set_ylim(0, counts.max() * 1.15)
    ax.grid(axis='y', alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    # dpi=150: resim cozunurlugu (yuksek = net ama buyuk dosya).
    plt.savefig(f"{FIGURES}/01_class_distribution.png", dpi=150)
    plt.close()
    print("Kaydedildi: 01_class_distribution.png")


def plot_missing_heatmap(df):
    """
    Her sutundaki eksik deger oranini yuzde olarak gosterir.
    Yuksek eksiklik orani olan sutunlar ozellik muhendisliginde dikkat gerektirir.
    """
    cols_with_missing = [c for c in TEXT_COLS + STRUCT_COLS if df[c].isnull().sum() > 0]
    if not cols_with_missing:
        print("Eksik deger gorseli: Secili sutunlarda eksik yok.")
        return

    missing_pct = df[cols_with_missing].isnull().mean() * 100
    _, ax = plt.subplots(figsize=(8, 4))
    missing_pct.sort_values(ascending=False).plot(kind='bar', ax=ax, color='#C44E52', edgecolor='white')
    ax.set_title('Eksik Deger Oranlari (%)', fontsize=13, pad=12)
    ax.set_ylabel('Eksik %')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
    ax.grid(axis='y', alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{FIGURES}/02_missing_values.png", dpi=150)
    plt.close()
    print("Kaydedildi: 02_missing_values.png")


def plot_text_length(df):
    """
    Sahte ve gercek ilanlarin metin uzunlugu dagilimini karsilastirir.
    Sahte ilanlar genellikle daha kisa ve az detaylidir.
    """
    df = df.copy()
    df['text_len'] = df['text'].str.len()  # Karakter sayisi

    _, ax = plt.subplots(figsize=(8, 4))
    for label, color, name in [(0, '#4C72B0', 'Gercek'), (1, '#DD8452', 'Sahte')]:
        subset = df[df['fraudulent'] == label]['text_len']
        # density=True: farkli buyuklukteki gruplari karsilastirmak icin normalize et
        # bins=60: histogramda 60 cubuk; okunakli olsun diye secildi, sonucu etkilemez.
        # alpha=0.6: saydamlik; iki grup ust uste gorunsun diye.
        ax.hist(subset, bins=60, alpha=0.6, color=color,
                label=f'{name} (medyan={subset.median():.0f})', density=True)
    ax.set_title('Metin Uzunlugu Dagilimi (Sahte vs Gercek)', fontsize=13, pad=12)
    ax.set_xlabel('Karakter Sayisi')
    ax.set_ylabel('Yogunluk')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{FIGURES}/03_text_length.png", dpi=150)
    plt.close()
    print("Kaydedildi: 03_text_length.png")


def plot_structural_features(df):
    """
    Yapisal ozelliklerin sahte/gercek ilanlara gore dagilimini gosterir.
    Ornek: Sahte ilanlarda sirket logosu daha az, uzaktan calisma daha fazla gorulur.
    Bu ozellikler modele ek sinyal saglar.
    """
    _, axes = plt.subplots(1, 3, figsize=(12, 4))
    titles = ['Uzaktan Calisma', 'Sirket Logosu', 'Sorular Iceriyor']

    for ax, col, title in zip(axes, STRUCT_COLS, titles):
        if col not in df.columns:
            continue
        # Her grup icin ozelliin ortalama degerini hesapla (0-1 ikili -> yuzde gibi davranir)
        grouped = df.groupby('fraudulent')[col].mean() * 100
        grouped.index = ['Gercek', 'Sahte']
        grouped.plot(kind='bar', ax=ax, color=['#4C72B0', '#DD8452'], edgecolor='white', rot=0)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel('Oran (%)')
        # 110: yuzde cubuklarinin ustundeki yaziya yer birakir (en fazla %100).
        ax.set_ylim(0, 110)
        ax.grid(axis='y', alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
        # Her cubugun ustune yuzde degerini yaz
        for bar in ax.patches:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9)

    plt.suptitle('Yapisal Ozellikler: Sahte vs Gercek', fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(f"{FIGURES}/04_structural_features.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Kaydedildi: 04_structural_features.png")


def run_eda():
    """EDA pipeline'ini calistirir - temizlenmis tam veri uzerinde."""
    df_full = pd.read_csv("data/cleaned_full.csv")
    print(f"Tam temiz veri: {len(df_full)} satir\n")

    plot_class_distribution(df_full)
    plot_missing_heatmap(df_full)
    plot_text_length(df_full)
    plot_structural_features(df_full)
    print("\nTum gorseller outputs/figures/ klasorune kaydedildi.")


if __name__ == "__main__":
    run_eda()
