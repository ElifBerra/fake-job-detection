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
import joblib
import os
import warnings

matplotlib.use('Agg')
warnings.filterwarnings('ignore')

from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD   # Boyut indirgeme
from sklearn.preprocessing import Normalizer      # Normalize etme

FIGURES = "outputs/figures"
os.makedirs(FIGURES, exist_ok=True)

N_CLUSTERS = 4   # Kac kume olusturulacak
TOP_TERMS  = 10  # Her kumede gosterilecek kelime sayisi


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

    # --- Boyut Indirgeme ---
    # TruncatedSVD: Seyrek matrisler icin PCA benzeri boyut indirgeme
    # 50 bilесene indirip normalize ediyoruz - K-Means icin daha iyi sonuc verir
    svd = TruncatedSVD(n_components=50, random_state=42)
    X_reduced = svd.fit_transform(X)
    X_norm = Normalizer().fit_transform(X_reduced)

    # --- K-Means Kumeleme ---
    # n_init=10: Farkli baslangic noktalarindan 10 kez calistir, en iyisini sec
    km = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
    labels = km.fit_predict(X)  # Her ilanin kume etiketi
    fake_df['cluster'] = labels

    print(f"\nKume dagilimi:")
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

    # --- 2D Gorselllestirme ---
    # SVD ile 2 bilesene indir -> scatter plot icin koordinat
    svd2d = TruncatedSVD(n_components=2, random_state=42)
    X_2d = svd2d.fit_transform(X)

    colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']
    fig, ax = plt.subplots(figsize=(8, 6))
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
    fig, axes = plt.subplots(1, N_CLUSTERS, figsize=(14, 4))
    for i, ax in enumerate(axes):
        terms = cluster_terms[i]
        scores = [km.cluster_centers_[i, list(feature_names).index(t)]
                  if t in feature_names else 0 for t in terms]
        ax.barh(terms[::-1], [abs(s) for s in scores[::-1]], color=colors[i], edgecolor='white')
        ax.set_title(f'Kume {i}', fontsize=11)
        ax.spines[['top', 'right']].set_visible(False)
    plt.suptitle('Kume Basina En Onemli Kelimeler (Sahte Ilanlar)', fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(f"{FIGURES}/08_cluster_terms.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Kaydedildi: 08_cluster_terms.png")

    return fake_df


if __name__ == "__main__":
    run_clustering()
