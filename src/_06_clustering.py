"""
Adım 6: Kümeleme (K-Means)
Sahte ilanlarda ortak kalıp var mı?
TF-IDF ile K-Means kümeleme, küme içeriklerini analiz et.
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
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer

FIGURES = "outputs/figures"
os.makedirs(FIGURES, exist_ok=True)

N_CLUSTERS = 4
TOP_TERMS  = 10


def run_clustering():
    df = pd.read_csv("data/cleaned_full.csv")
    fake_df = df[df['fraudulent'] == 1].copy()
    print(f"Sahte ilan sayısı: {len(fake_df)}")

    # TF-IDF (sadece sahte ilanlar)
    tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X = tfidf.fit_transform(fake_df['text'].fillna(''))

    # Boyut indirgeme (görselleştirme için)
    svd = TruncatedSVD(n_components=50, random_state=42)
    X_reduced = svd.fit_transform(X)
    X_norm = Normalizer().fit_transform(X_reduced)

    # K-Means
    km = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    fake_df['cluster'] = labels

    print(f"\nKüme dağılımı:")
    print(fake_df['cluster'].value_counts().sort_index())

    # Her kümedeki en önemli kelimeler
    feature_names = tfidf.get_feature_names_out()
    order_centroids = km.cluster_centers_.argsort()[:, ::-1]

    print("\n--- Her Kümedeki En Önemli Kelimeler ---")
    cluster_terms = {}
    for i in range(N_CLUSTERS):
        terms = [feature_names[ind] for ind in order_centroids[i, :TOP_TERMS]]
        cluster_terms[i] = terms
        print(f"Küme {i}: {', '.join(terms)}")

    # 2D görselleştirme (SVD ile)
    svd2d = TruncatedSVD(n_components=2, random_state=42)
    X_2d = svd2d.fit_transform(X)

    colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']
    fig, ax = plt.subplots(figsize=(8, 6))
    for i in range(N_CLUSTERS):
        mask = labels == i
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   c=colors[i], label=f'Küme {i} ({mask.sum()})',
                   alpha=0.5, s=20, edgecolors='none')
    ax.set_title('K-Means Kümeleme — Sahte İlanlar (SVD 2D)', fontsize=13, pad=12)
    ax.set_xlabel('SVD Bileşen 1')
    ax.set_ylabel('SVD Bileşen 2')
    ax.legend()
    ax.grid(alpha=0.2)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{FIGURES}/07_clustering.png", dpi=150)
    plt.close()
    print("\nKaydedildi: 07_clustering.png")

    # Küme kelime görseli
    fig, axes = plt.subplots(1, N_CLUSTERS, figsize=(14, 4))
    for i, ax in enumerate(axes):
        terms = cluster_terms[i]
        scores = [km.cluster_centers_[i, list(feature_names).index(t)]
                  if t in feature_names else 0 for t in terms]
        ax.barh(terms[::-1], [abs(s) for s in scores[::-1]], color=colors[i], edgecolor='white')
        ax.set_title(f'Küme {i}', fontsize=11)
        ax.spines[['top', 'right']].set_visible(False)
    plt.suptitle('Küme Başına En Önemli Kelimeler (Sahte İlanlar)', fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(f"{FIGURES}/08_cluster_terms.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Kaydedildi: 08_cluster_terms.png")

    return fake_df


if __name__ == "__main__":
    run_clustering()
