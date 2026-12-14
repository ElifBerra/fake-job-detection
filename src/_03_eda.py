"""
Adım 3: Keşifsel Veri Analizi (EDA - Exploratory Data Analysis)
Verinin yapısını görsel olarak anlamak için grafikler üretir:
- Sınıf dağılımı (kaç gerçek, kaç sahte)
- Eksik değer oranları
- Metin uzunluğu dağılımı (sahte vs gerçek)
- Yapısal özellikler (logo, soru, uzaktan çalışma)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import os

# 'Agg' backend: ekran yokken (sunucu ortamında) grafik kaydetmek için
matplotlib.use('Agg')

FIGURES = "outputs/figures"
os.makedirs(FIGURES, exist_ok=True)  # Klasör yoksa oluştur

# Metin ve yapısal sütunlar
TEXT_COLS   = ['title', 'company_profile', 'description', 'requirements', 'benefits']
STRUCT_COLS = ['telecommuting', 'has_company_logo', 'has_questions']


def plot_class_distribution(df):
    """
    Gerçek ve sahte ilan sayılarını çubuk grafik olarak gösterir.
    Veri setindeki dengesizliği (imbalance) görselleştirir.
    """
    counts = df['fraudulent'].value_counts().sort_index()
    labels = ['Gerçek (0)', 'Sahte (1)']
    colors = ['#4C72B0', '#DD8452']

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, counts.values, color=colors, edgecolor='white', linewidth=1.5)
    # Her çubuğun üstüne değeri yaz
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                f'{val:,}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax.set_title('Sınıf Dağılımı (Ham Veri)', fontsize=13, pad=12)
    ax.set_ylabel('İlan Sayısı')
    ax.set_ylim(0, counts.max() * 1.15)
    ax.grid(axis='y', alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{FIGURES}/01_class_distribution.png", dpi=150)
    plt.close()
    print("Kaydedildi: 01_class_distribution.png")


def plot_missing_heatmap(df):
    """
    Her sütundaki eksik değer oranını yüzde olarak gösterir.
    Yüksek eksiklik oranı olan sütunlar özellik mühendisliğinde dikkat gerektirir.
    """
    cols_with_missing = [c for c in TEXT_COLS + STRUCT_COLS if df[c].isnull().sum() > 0]
    if not cols_with_missing:
        print("Eksik değer görseli: Seçili sütunlarda eksik yok.")
        return

    missing_pct = df[cols_with_missing].isnull().mean() * 100
    fig, ax = plt.subplots(figsize=(8, 4))
    missing_pct.sort_values(ascending=False).plot(kind='bar', ax=ax, color='#C44E52', edgecolor='white')
    ax.set_title('Eksik Değer Oranları (%)', fontsize=13, pad=12)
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
    Sahte ve gerçek ilanların metin uzunluğu dağılımını karşılaştırır.
    Sahte ilanlar genellikle daha kısa ve az detaylı olur.
    """
    df = df.copy()
    df['text_len'] = df['text'].str.len()  # Karakter sayısı

    fig, ax = plt.subplots(figsize=(8, 4))
    for label, color, name in [(0, '#4C72B0', 'Gerçek'), (1, '#DD8452', 'Sahte')]:
        subset = df[df['fraudulent'] == label]['text_len']
        # density=True: farklı büyüklükteki grupları karşılaştırmak için normalize et
        ax.hist(subset, bins=60, alpha=0.6, color=color,
                label=f'{name} (medyan={subset.median():.0f})', density=True)
    ax.set_title('Metin Uzunluğu Dağılımı (Sahte vs Gerçek)', fontsize=13, pad=12)
    ax.set_xlabel('Karakter Sayısı')
    ax.set_ylabel('Yoğunluk')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{FIGURES}/03_text_length.png", dpi=150)
    plt.close()
    print("Kaydedildi: 03_text_length.png")


def plot_structural_features(df):
    """
    Yapısal özelliklerin sahte/gerçek ilanlara göre dağılımını gösterir.
    Örnek: Sahte ilanlarda şirket logosu daha az, uzaktan çalışma daha fazla görülür.
    Bu özellikler modele ek sinyal sağlar.
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    titles = ['Uzaktan Çalışma', 'Şirket Logosu', 'Sorular İçeriyor']

    for ax, col, title in zip(axes, STRUCT_COLS, titles):
        if col not in df.columns:
            continue
        # Her grup için özelliğin ortalama değerini hesapla (0-1 ikili → yüzde gibi davranır)
        grouped = df.groupby('fraudulent')[col].mean() * 100
        grouped.index = ['Gerçek', 'Sahte']
        grouped.plot(kind='bar', ax=ax, color=['#4C72B0', '#DD8452'], edgecolor='white', rot=0)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel('Oran (%)')
        ax.set_ylim(0, 110)
        ax.grid(axis='y', alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
        # Her çubuğun üstüne yüzde değerini yaz
        for bar in ax.patches:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9)

    plt.suptitle('Yapısal Özellikler: Sahte vs Gerçek', fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(f"{FIGURES}/04_structural_features.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Kaydedildi: 04_structural_features.png")


def run_eda():
    """EDA pipeline'ını çalıştırır — temizlenmiş tam veri üzerinde."""
    df_full = pd.read_csv("data/cleaned_full.csv")
    print(f"Tam temiz veri: {len(df_full)} satır\n")

    plot_class_distribution(df_full)
    plot_missing_heatmap(df_full)
    plot_text_length(df_full)
    plot_structural_features(df_full)
    print("\nTüm görseller outputs/figures/ klasörüne kaydedildi.")


if __name__ == "__main__":
    run_eda()
