"""
Adim 5: Model Egitimi ve Karsilastirma
Uc farkli siniflandirma algoritmasi egitilir ve karsilastirilir:

1. Lojistik Regresyon:
   - Lineer bir model; her ozellge bir katsayi atar
   - Hizli, yorumlanabilir, baseline model olarak idealdir

2. Random Forest (Rastgele Orman):
   - Birden fazla karar agacinin oylamasiyla karar verir
   - Genellikle en iyi performansi verir

3. Naive Bayes:
   - Kelime olasiliklarina dayali istatistiksel model
   - Metin siniflandirmada klasik bir yontemdir

Metrikler:
- Accuracy : Genel dogruluk orani
- Precision: Sahte dedgimizin gercekten sahte olma orani
- Recall   : Gercek sahtelerden kacini yakaladik
- F1       : Precision ve Recall'in harmonik ortalamasi (dengesiz veri icin onemli)
- ROC-AUC  : Modelin ayirt etme gucu (1.0 = mukemmel)

NEDEN SADECE BU 3 MODEL?
- Dersin istedigi/sectigimiz uc modeldir ve uc farkli aileyi temsil eder: Lojistik Regresyon (dogrusal),
  Random Forest (karar agaci toplulugu), Naive Bayes (olasilik tabanli).
- SVM, XGBoost, sinir agi, BERT gibi modeller DENENMEDI; bu bir sinirliliktir (gelecek calisma).

HANGISINI KULLANDIK, NEDEN?
- Uygulamada uc model de secilebilir; varsayilan Random Forest.
- Dengeli testte Random Forest F1, recall ve ROC-AUC'de en iyi. Gercek dagilim testinde ise
  Naive Bayes F1'de biraz onde (0.502 - 0.469), Random Forest ise en cok sahteyi yakaliyor (recall 0.94).
  Yani "tek en iyi model" yok; kacirmamak onemliyse Random Forest, yanlis alarm azaltmak onemliyse Naive Bayes.

BU DOSYADA NE VAR:
- load_data          : 04. adimda kaydedilen egitim/test matrislerini yukler
- evaluate           : verilen sette (egitim veya test) accuracy, precision, recall, F1, ROC-AUC hesaplar
- plot_confusion     : karisiklik matrisi resmi
- plot_comparison    : modelleri yan yana karsilastiran grafik
- plot_top_features  : Lojistik Regresyon'un en ayirt edici kelimeleri
- run_modeling       : uc modeli EGITIM setiyle egitir, TEST setinde olcer, modelleri kaydeder
                       (egitim setinde de olcup train_test_results.csv'ye yazar: asiri ogrenme kontrolu)
Bu dosyadaki metrikler DENGELI test setindedir (269 ilan). Gercek dagilim testi 07. adimdadir.
"""

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings

matplotlib.use('Agg')
warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)

FIGURES = "outputs/figures"
MODELS  = "outputs/models"
os.makedirs(FIGURES, exist_ok=True)


def load_data():
    """Onceki adimda kaydedilen egitim/test verilerini yukler."""
    X_train = joblib.load(f"{MODELS}/X_train.pkl")
    X_test  = joblib.load(f"{MODELS}/X_test.pkl")
    y_train = joblib.load(f"{MODELS}/y_train.pkl")
    y_test  = joblib.load(f"{MODELS}/y_test.pkl")
    return X_train, X_test, y_train, y_test


def evaluate(name, model, X, y):
    """
    Verilen set (egitim veya test) uzerinde tahmin yapar ve temel metrikleri hesaplar.
    predict_proba: her sinif icin olasilik dondurur - ROC-AUC icin gerekli.
    """
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]  # Sahte (1) olasiliklari
    return {
        'Model'    : name,
        'Accuracy' : round(accuracy_score(y, y_pred), 4),
        'Precision': round(precision_score(y, y_pred), 4),
        'Recall'   : round(recall_score(y, y_pred), 4),
        'F1'       : round(f1_score(y, y_pred), 4),
        'ROC-AUC'  : round(roc_auc_score(y, y_prob), 4),
    }


def plot_confusion(model, name, X_test, y_test):
    """
    Confusion Matrix (Karisiklik Matrisi) cizer.
    - Sol ust: Gercek -> Gercek tahmin (dogru negatif)
    - Sag alt: Sahte -> Sahte tahmin (dogru pozitif)
    - Sag ust: Gercek -> Sahte tahmin (yanlis pozitif / False Positive)
    - Sol alt: Sahte -> Gercek tahmin (kacarilan sahte / False Negative)
    """
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    _, ax = plt.subplots(figsize=(5, 4))
    # Heatmap: her kutuya ilan sayisini yazar, koyu renk = cok ilan
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Gercek', 'Sahte'],
                yticklabels=['Gercek', 'Sahte'], ax=ax)
    ax.set_title(f'Confusion Matrix - {name}', pad=12)
    ax.set_ylabel('Gercek Etiket')
    ax.set_xlabel('Tahmin Edilen')
    plt.tight_layout()
    fname = name.lower().replace(' ', '_')
    plt.savefig(f"{FIGURES}/cm_{fname}.png", dpi=150)
    plt.close()


def plot_comparison(results_df):
    """
    Tum modellerin metriklerini yan yana cubuk grafikte karsilastirir.
    En iyi model kolayca gorulur.
    """
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']
    x = np.arange(len(metrics))
    # 0.25: uc modelin cubugu yan yana sigsin diye (3 x 0.25 < 1).
    width = 0.25  # Her modelin cubuk genisligi
    colors = ['#4C72B0', '#55A868', '#DD8452']

    _, ax = plt.subplots(figsize=(10, 5))
    # Her model icin bir renk, her metrik icin bir cubuk grubu
    for i, (_, row) in enumerate(results_df.iterrows()):
        vals = [row[m] for m in metrics]
        ax.bar(x + i * width, vals, width, label=row['Model'], color=colors[i], edgecolor='white')

    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics)
    # Skorlar 0-1 arasi; 1.1: ustte bosluk kalsin.
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Skor')
    ax.set_title('Model Karsilastirmasi', fontsize=13, pad=12)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{FIGURES}/05_model_comparison.png", dpi=150)
    plt.close()
    print("Kaydedildi: 05_model_comparison.png")


# top_n=20: grafikte her iki yonde 20 kelime gosterilir (okunakli olsun diye).
def plot_top_features(model, tfidf, top_n=20):
    """
    Lojistik Regresyon katsayilarina gore en ayirt edici kelimeleri gosterir.
    Pozitif katsayi -> sahte ilani isaretler
    Negatif katsayi -> gercek ilani isaretler
    """
    # Kelime adlari: TF-IDF sutunlarinin sirasiyla ayni
    feature_names = tfidf.get_feature_names_out()
    n_tfidf = len(feature_names)
    # Yalnizca TF-IDF katsayilarini al (yapisal ozellikler haric)
    coef = model.coef_[0][:n_tfidf]
    top_fake = np.argsort(coef)[-top_n:][::-1]  # En buyuk katsayilar -> sahte
    top_real = np.argsort(coef)[:top_n]          # En kucuk katsayilar -> gercek

    # Sol grafik: sahteyi isaretleyen kelimeler, sag grafik: gercegi isaretleyen kelimeler
    _, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, indices, title, color in [
        (axes[0], top_fake, f'Sahte ilanlari isaretleyen {top_n} kelime', '#DD8452'),
        (axes[1], top_real, f'Gercek ilanlari isaretleyen {top_n} kelime', '#4C72B0'),
    ]:
        words = [feature_names[i] for i in indices]
        scores = [abs(coef[i]) for i in indices]
        ax.barh(words[::-1], scores[::-1], color=color, edgecolor='white')
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('|Katsayi|')
        ax.spines[['top', 'right']].set_visible(False)

    plt.suptitle('Lojistik Regresyon - En Onemli Ozellikler', fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(f"{FIGURES}/06_top_features.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Kaydedildi: 06_top_features.png")


def run_modeling():
    """Model egitim pipeline'ini calistirir."""
    X_train, X_test, y_train, y_test = load_data()
    tfidf = joblib.load(f"{MODELS}/tfidf.pkl")

    # --- Model Tanimlari ---
    # Hiperparametreler (max_iter, n_estimators, alpha) ayarlanarak aranmadi; yaygin degerlerle elle verildi.
    # max_iter=1000: varsayilan 100 yakinsama icin yetmeyebilir, 1000 guvenli.
    # n_estimators=200: agac sayisi; 100-500 arasi yaygin, fazlasi sureyi uzatir kazanci azdir.
    # alpha=0.1: Naive Bayes'te egitimde gorulmeyen kelimeye sifir olasilik verilmesin diye eklenen kucuk sayi (varsayilan 1.0; 0.1 metinde yaygin).
    models = {
        'Lojistik Regresyon': LogisticRegression(
            max_iter=1000,           # Yakinsama icin maksimum iterasyon
            class_weight='balanced', # Sinif agirliklarini otomatik dengele
            # random_state=42: sabit tohum; her calistirmada ayni rastgele secim/sonuc cikar (tekrarlanabilirlik). 42'nin ozel bir anlami yok, yazilimda yaygin bir gelenek; ayarlanarak secilmedi.
            random_state=42
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=200,        # 200 karar agaci
            class_weight='balanced',
            # random_state=42: sabit tohum; her calistirmada ayni rastgele secim/sonuc cikar (tekrarlanabilirlik). 42'nin ozel bir anlami yok, yazilimda yaygin bir gelenek; ayarlanarak secilmedi.
            random_state=42,
            n_jobs=-1                # Tum CPU cekirdeklerini kullan
        ),
        'Naive Bayes': MultinomialNB(
            alpha=0.1                # Laplace duzeltme katsayisi
        ),
    }

    results = []
    train_test = []  # her model icin egitim ve test skoru yan yana
    for name, model in models.items():
        print(f"\n--- {name} egitiliyor... ---")
        model.fit(X_train, y_train)  # Model egitimi
        metrics = evaluate(name, model, X_test, y_test)
        results.append(metrics)
        # Ayni metrikler modelin ogrendigi egitim setinde de olculur; testten cok yuksekse asiri ogrenme var demektir
        train_metrics = evaluate(name, model, X_train, y_train)
        # Egitim setinin karisiklik matrisi sayilari (TN: dogru gercek, FP: yanlis alarm, FN: kacan sahte, TP: yakalanan sahte)
        tn, fp, fn, tp = confusion_matrix(y_train, model.predict(X_train)).ravel()
        train_test.append({'Set': 'Egitim', **train_metrics, 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp})
        tn, fp, fn, tp = confusion_matrix(y_test, model.predict(X_test)).ravel()
        train_test.append({'Set': 'Test', **metrics, 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp})
        plot_confusion(model, name, X_test, y_test)
        # Egitilmis modeli kaydet
        joblib.dump(model, f"{MODELS}/{name.lower().replace(' ', '_')}.pkl")
        # Detayli siniflandirma raporu
        print(classification_report(y_test, model.predict(X_test), target_names=['Gercek', 'Sahte']))

    # --- Sonuclari Karsilastir ---
    results_df = pd.DataFrame(results)
    print("\n" + "=" * 60)
    print("MODEL KARSILASTIRMA TABLOSU")
    print("=" * 60)
    print(results_df.to_string(index=False))
    results_df.to_csv("outputs/model_results.csv", index=False)

    # Egitim ve test skorlarini tablo yapar, ekrana yazar ve arayuzun okuyacagi dosyaya kaydeder
    train_test_df = pd.DataFrame(train_test)
    print("\nEGITIM - TEST KARSILASTIRMASI")
    print(train_test_df.to_string(index=False))
    train_test_df.to_csv("outputs/train_test_results.csv", index=False)

    plot_comparison(results_df)

    # En iyi Lojistik Regresyon modeliyle ozellik onem grafigi
    lr_model = joblib.load(f"{MODELS}/lojistik_regresyon.pkl")
    plot_top_features(lr_model, tfidf)

    # F1 skoruna gore en iyi modeli belirle
    best = results_df.loc[results_df['F1'].idxmax(), 'Model']
    print(f"\nEn iyi model (F1'e gore): {best}")


# Dosya dogrudan calistirilirsa model egitimini calistir
if __name__ == "__main__":
    run_modeling()
