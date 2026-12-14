"""
Adım 6: Kümeleme Analizi (K-Means Clustering)
Denetimli öğrenme (sınıflandırma) yerine denetimsiz öğrenme kullanarak
sahte ilanlardaki ortak kalıpları keşfeder.

K-Means: Veriyi K adet kümeye böler. Birbirine benzer ilanlar
aynı kümede toplanır. Her kümedeki en sık kelimeler incelenerek
sahte ilanların farklı tipleri ortaya çıkar.

Örnek bulgular:
- Küme A: "evden çalış, nakit, kolay para" → klasik dolandırıcılık
- Küme B: "petrol, gaz, mühendis" → sektöre özel sahte ilanlar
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

N_CLUSTERS = 4   # Kaç küme oluşturulacak
TOP_TERMS  = 10  # Her kümede gösterilecek kelime sayısı


def run_clustering():
    """
    Sahte ilanlar üzerinde K-Means kümeleme uygular.
    Küme merkezlerindeki en yüksek TF-IDF ağırlıklı kelimeler
    her kümenin "imzasını" oluşturur.
    """
    # Tam temizlenmiş veriyi yükle (sadece sahte ilanları al)
    df = pd.read_csv("data/cleaned_full.csv")
    fake_df = df[df['fraudulent'] == 1].copy()
    print(f"Sahte ilan sayısı: {len(fake_df)}")

    # Sadece sahte ilanlar üzerinde TF-IDF uygula
    tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X = tfidf.fit_transform(fake_df['text'].fillna(''))

    # --- Boyut İndirgeme ---
    # TruncatedSVD: Seyrek matrisler için PCA benzeri boyut indirgeme
    # 50 bileşene indirip normalize ediyoruz — K-Means için daha iyi sonuç verir
    svd = TruncatedSVD(n_components=50, random_state=42)
    X_reduced = svd.fit_transform(X)
    X_norm = Normalizer().fit_transform(X_reduced)

    # --- K-Means Kümeleme ---
    # n_init=10: Farklı başlangıç noktalarıyla 10 kez çalıştır, en iyisini seç
    km = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
    labels = km.fit_predict(X)  # Her ilanın küme etiketi
    fake_df['cluster'] = labels

    print(f"\nKüme dağılımı:")
    print(fake_df['cluster'].value_counts().sort_index())

    # --- Her Kümedeki En Önemli Kelimeler ---
    feature_names = tfidf.get_feature_names_out()
    # Her küme merkezini büyükten küçüğe sırala → en temsil edici kelimeler
    order_centroids = km.cluster_centers_.argsort()[:, ::-1]

    print("\n--- Her Kümedeki En Önemli Kelimeler ---")
    cluster_terms = {}
    for i in range(N_CLUSTERS):
        terms = [feature_names[ind] for ind in order_centroids[i, :TOP_TERMS]]
        cluster_terms[i] = terms
        print(f"Küme {i}: {', '.join(terms)}")

    # --- 2D Görselleştirme ---
    # SVD ile 2 bileşene indir → scatter plot için koordinat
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

    # --- Küme Kelime Grafiği ---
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
