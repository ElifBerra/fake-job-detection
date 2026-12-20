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

BU DOSYADA NE VAR:
- NAME_RULES / cluster_name : kume adini one cikan ifadelerden bulan kurallar
- structural_rates          : bir gruptaki logo / soru / uzaktan calisma orani
- build_summary             : her kume icin arayuzdeki tabloyu ve ornek ilanlari hazirlar (cluster_summary.json)
- run_clustering            : TF-IDF + K-Means, 2 boyutlu grafik, kume kelime grafigi

KUMELEME HANGI VERIYLE YAPILDI?
- data/cleaned_full.csv icindeki TUM 672 sahte ilanla. Egitim/test ayrimi YOKTUR: kumeleme etiketle tahmin
  yapmaz (denetimsiz ogrenme), bu yuzden siniflandirma sonuclarini etkilemez.
- Arayuzdeki "Gercek ilanlar" satiri ayni temiz veriden 14.890 gercek ilanin ortalamasidir.

NEDEN 4 KUME? (durustce)
- Silhouette skoru k=2..8 icin 0.02 - 0.09 arasinda ve k arttikca artiyor: veride net bir "dogru k" yok.
  k=4 icin 0.055. K=4 silhouette ile DOGRULANMADI; elle secildi: k=4'te anlamli, kucuk gruplar
  (petrol-gaz 49, evden is 51, bonus/ise alim 93) ayriliyor, kalan 479 ilan "genel" kaliyor.
- Kume ici ve kumeler arasi ayrim zayif (silhouette dusuk). Kumeler kesin sinif degil, kaba bir ozettir.

STOP WORD (the, and, to) NEDEN CIKARILMADI? Etkisi denendi (k=4, stop_words='english'): kume boyutlari
511 / 61 / 51 / 49 oldu, yani yapi ayni; sadece kume 0 ve 3'teki 'and, the, to' listeden gider ve
yorum kolaylasir. Siniflandirma modelleri bu dosyadan etkilenmez.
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

# 4: elle secildi (silhouette ile dogrulanmadi, bkz. dosya basi). Degistirmek icin sadece bu sayi yeter.
N_CLUSTERS = 4   # Kac kume olusturulacak
# 10: her kumede gosterilecek kelime sayisi; tablo ve grafikte okunabilir uzunluk.
TOP_TERMS  = 10  # Her kumede gosterilecek kelime sayisi


# Kume adlari: (aranan ifade, ad). Ad, kumenin one cikan ifadelerine bakilarak elle verildi.
# Hicbir kural uymazsa kume "genel" sayilir. Sira degisse de adlar ifadeye gore bulunur.
# Kume adlari neden elle? K-Means kumelere yalnizca numara verir (0,1,2,3); ad vermek insan yorumudur.
# Burada her ad, kumenin one cikan ifadelerine bakilarak YAZILMIS bir kuraldan (ifade -> ad) otomatik bulunur.
# Kume sirasi degisse bile ad dogru ifadeden bulunur. Yeni bir kume sayisi denenirse kurallar guncellenmelidir.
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
        # 3: arayuzde her kume icin merkeze en yakin (en tipik) 3 ilan gosterilir.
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
            # head(5): en sik gecen 5 baslik.
            "top_titles": [[t, int(c)] for t, c in group['title'].value_counts().head(5).items()],
            # [:300]: ilanin ilk 300 karakteri onizleme olarak saklanir.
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
    # Yalnizca sahte ilanlar (672). Egitim/test ayrimi yok: kumeleme etiketle tahmin yapmaz.
    fake_df = df[df['fraudulent'] == 1].copy()
    print(f"Sahte ilan sayisi: {len(fake_df)}")

    # Sadece sahte ilanlar uzerinde TF-IDF uygula
    # 3000: sadece 672 ilan var, siniflandirmadaki 5000'den kucuk tutuldu (elle secim).
    # Bu TF-IDF siniflandirma icin kullanilan degildir; yalnizca sahte ilanlarin metninden ogrenilir.
    tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X = tfidf.fit_transform(fake_df['text'].fillna(''))

    # --- K-Means Kumeleme ---
    # K-Means dogrudan TF-IDF matrisi uzerinde calisir (boyut indirgeme yok)
    # n_init=10: Farkli baslangic noktalarindan 10 kez calistir, en iyisini sec
    # K-Means her ilani en yakin kume merkezine atar: bir ilan tek bir kumede olur (kesin atama).
    # Ayni kelime (ornegin 'and') birden cok kumenin listesinde cikabilir, cunku liste her kumenin merkezindeki en yuksek agirlikli kelimelerdir.
    # n_init=10: farkli baslangic noktalariyla 10 kez dener, en iyisini secer.
    # random_state=42: sabit tohum; her calistirmada ayni rastgele secim/sonuc cikar (tekrarlanabilirlik). 42'nin ozel bir anlami yok, yazilimda yaygin bir gelenek; ayarlanarak secilmedi.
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
    # SVD (TruncatedSVD): 3000 boyutlu TF-IDF'i grafikte cizebilmek icin 2 boyuta indirir.
    # 'SVD Bilesen 1/2' = verideki degisimi en cok aciklayan iki yon. Eksen degerlerinin tek basina anlami yok;
    # birbirine yakin noktalar benzer metinli ilanlardir. 2 boyuta inince bilgi kaybolur, bu yuzden kumeler resimde ic ice gorunebilir.
    # random_state=42: sabit tohum; her calistirmada ayni rastgele secim/sonuc cikar (tekrarlanabilirlik). 42'nin ozel bir anlami yok, yazilimda yaygin bir gelenek; ayarlanarak secilmedi.
    svd2d = TruncatedSVD(n_components=2, random_state=42)
    X_2d = svd2d.fit_transform(X)

    # Her kume icin ayri renk; ilanlar nokta olarak cizilir
    colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']
    _, ax = plt.subplots(figsize=(8, 6))
    for i in range(N_CLUSTERS):
        mask = labels == i
        # alpha=0.5: saydamlik (ust uste binen noktalar gorunsun); s=20: nokta boyu.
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
        # Cubuk uzunlugu = kelimenin KUME MERKEZINDEKI TF-IDF agirligi (kelime o kumede ne kadar tipik).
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
