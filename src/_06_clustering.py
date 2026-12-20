"""
Adim 6: Kumeleme Analizi (K-Means Clustering)
Denetimli ogrenme (siniflandirma) yerine denetimsiz ogrenme kullanarak
sahte ilanlardaki ortak kaliplari kesifeder.

K-Means: Veriyi K adet kumeye boler. Birbirine benzer ilanlar
ayni kumede toplanir. Her kumedeki en sik kelimeler incelenerek
sahte ilanlarin farkli tipleri ortaya cikar.

Ornek bulgular:
- Kume A: "evden calis, nakit, kolay para" -> klasik dolandiricilik
- Kume B: "petrol, gaz, muhendis" -> sektore ozel sahte ilanlar
"""

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import json
import os
import warnings

matplotlib.use('Agg')
warnings.filterwarnings('ignore')

from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD   # Yalnizca 2D gorsel icin kullanilir

FIGURES = "outputs/figures"
os.makedirs(FIGURES, exist_ok=True)

N_CLUSTERS = 4   # Kac kume olusturulacak
TOP_TERMS  = 10  # Her kumede gosterilecek kelime sayisi


# Kume adlari: (aranan ifade, ad). Ad, kumenin one cikan ifadelerine bakilarak elle verildi.
# Hicbir kural uymazsa kume "genel" sayilir. Sira degisse de adlar ifadeye gore bulunur.
NAME_RULES = [
    ("gas", "Petrol ve gaz sekt\u00f6r\u00fc"),
    ("cash", "Evden, yar\u0131 zamanl\u0131 i\u015f"),
    ("bonus", "\u0130\u015fe al\u0131m ve bonus"),
]
DEFAULT_NAME = "Genel ve kar\u0131\u015f\u0131k"
STRUCT = {"has_company_logo": "logo", "has_questions": "questions", "telecommuting": "telecommuting"}


def cluster_name(terms):
    """Kumenin one cikan ifadelerine gore adini bulur."""
    text = " ".join(terms)
    return next((name for keyword, name in NAME_RULES if keyword in text), DEFAULT_NAME)


def structural_rates(data):
    """Bir ilan grubunda logo / soru / uzaktan calisma oranlari (%)."""
    return {key: round(float(data[col].fillna(0).mean() * 100), 1) for col, key in STRUCT.items()}


def build_summary(fake_df, real_df, X, km, cluster_terms):
    """
    Her kume icin arayuzde gosterilecek ozeti hazirlar:
    boyut, ifadeler, yapisal oranlar, sik basliklar ve kume merkezine en yakin ornek ilanlar.
    """
    # Her ilanin kendi kume merkezine uzakligi: en kucuk olanlar kumeyi en iyi temsil eder
    distance = km.transform(X)[np.arange(len(fake_df)), fake_df['cluster'].to_numpy()]
    fake_df = fake_df.assign(distance=distance)

    clusters = []
    for i in range(N_CLUSTERS):
        group = fake_df[fake_df['cluster'] == i]
        examples = group.nsmallest(3, 'distance')
        clusters.append({
            "id": i,
            "name": cluster_name(cluster_terms[i]),
            "size": int(len(group)),
            "share": round(len(group) / len(fake_df) * 100, 1),
            "terms": cluster_terms[i],
            "rates": structural_rates(group),
            "median_length": int(group['text'].str.len().median()),
            "unique_titles": int(group['title'].nunique()),
            "top_titles": [[t, int(c)] for t, c in group['title'].value_counts().head(5).items()],
            "examples": [{"title": str(r['title']), "snippet": str(r['text'])[:300]}
                         for _, r in examples.iterrows()],
        })

    return {
        "clusters": clusters,
        "all_fake": {"size": int(len(fake_df)), "rates": structural_rates(fake_df),
                     "median_length": int(fake_df['text'].str.len().median())},
        "real": {"rates": structural_rates(real_df), "median_length": int(real_df['text'].str.len().median())},
    }


def run_clustering():
    """
    Sahte ilanlar uzerinde K-Means kumeleme uygular.
    Kume merkezlerindeki en yuksek TF-IDF agirlikli kelimeler
    her kumenin 'imzasini' olusturur.
    """
    # Tam temizlenmis veriyi yukle (sadece sahte ilanlari al)
    df = pd.read_csv("data/cleaned_full.csv")
    fake_df = df[df['fraudulent'] == 1].copy()
    print(f"Sahte ilan sayisi: {len(fake_df)}")

    # Sadece sahte ilanlar uzerinde TF-IDF uygula
    tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X = tfidf.fit_transform(fake_df['text'].fillna(''))

    # --- K-Means Kumeleme ---
    # K-Means dogrudan TF-IDF matrisi uzerinde calisir (boyut indirgeme yok)
    # n_init=10: Farkli baslangic noktalarindan 10 kez calistir, en iyisini sec
    km = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
    labels = km.fit_predict(X)  # Her ilanin kume etiketi
    fake_df['cluster'] = labels

    print("\nKume dagilimi:")
    print(fake_df['cluster'].value_counts().sort_index())

    # --- Her Kumedeki En Onemli Kelimeler ---
    feature_names = tfidf.get_feature_names_out()
    # Her kume merkezini buyukten kucuge sirala -> en temsil edici kelimeler
    order_centroids = km.cluster_centers_.argsort()[:, ::-1]

    print("\n--- Her Kumedeki En Onemli Kelimeler ---")
    cluster_terms = {}
    for i in range(N_CLUSTERS):
        terms = [feature_names[ind] for ind in order_centroids[i, :TOP_TERMS]]
        cluster_terms[i] = terms
        print(f"Kume {i}: {', '.join(terms)}")

    # --- Kume ozeti (arayuzdeki Kumeleme sekmesi bunu okur) ---
    summary = build_summary(fake_df, df[df['fraudulent'] == 0], X, km, cluster_terms)
    with open("outputs/cluster_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print("Kaydedildi: outputs/cluster_summary.json")

    # --- 2D Gorselllestirme ---
    # SVD ile 2 bilesene indir -> scatter plot icin koordinat
    svd2d = TruncatedSVD(n_components=2, random_state=42)
    X_2d = svd2d.fit_transform(X)

    # Her kume icin ayri renk; ilanlar nokta olarak cizilir
    colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']
    _, ax = plt.subplots(figsize=(8, 6))
    for i in range(N_CLUSTERS):
        mask = labels == i
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   c=colors[i], label=f'Kume {i} ({mask.sum()})',
                   alpha=0.5, s=20, edgecolors='none')
    ax.set_title('K-Means Kumeleme - Sahte Ilanlar (SVD 2D)', fontsize=13, pad=12)
    ax.set_xlabel('SVD Bilesen 1')
    ax.set_ylabel('SVD Bilesen 2')
    ax.legend()
    ax.grid(alpha=0.2)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{FIGURES}/07_clustering.png", dpi=150)
    plt.close()
    print("\nKaydedildi: 07_clustering.png")

    # --- Kume Kelime Grafigi ---
    # Her kume icin ayri bir grafik: cubuk uzunlugu = kelimenin kume merkezindeki agirligi
    _, axes = plt.subplots(1, N_CLUSTERS, figsize=(14, 4))
    names = list(feature_names)
    for i, ax in enumerate(axes):
        terms = cluster_terms[i]
        scores = [km.cluster_centers_[i, names.index(t)] for t in terms]
        ax.barh(terms[::-1], scores[::-1], color=colors[i], edgecolor='white')
        ax.set_title(f'Kume {i}', fontsize=11)
        ax.spines[['top', 'right']].set_visible(False)
    plt.suptitle('Kume Basina En Onemli Kelimeler (Sahte Ilanlar)', fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(f"{FIGURES}/08_cluster_terms.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Kaydedildi: 08_cluster_terms.png")


# Dosya dogrudan calistirilirsa kumelemeyi calistir
if __name__ == "__main__":
    run_clustering()
