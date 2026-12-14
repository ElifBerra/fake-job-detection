"""
Adım 5: Model Eğitimi ve Karşılaştırma
Üç farklı sınıflandırma algoritması eğitilir ve karşılaştırılır:

1. Lojistik Regresyon:
   - Lineer bir model; her özelliğe bir katsayı atar
   - Hızlı, yorumlanabilir, baseline model olarak idealdir

2. Random Forest (Rastgele Orman):
   - Birden fazla karar ağacının oylamasıyla karar verir
   - Genellikle en iyi performansı verir

3. Naive Bayes:
   - Kelime olasılıklarına dayalı istatistiksel model
   - Metin sınıflandırmada klasik bir yöntemdir

Metrikler:
- Accuracy : Genel doğruluk oranı
- Precision: Sahte dediğimizin gerçekten sahte olma oranı
- Recall   : Gerçek sahtelerden kaçını yakaladık
- F1       : Precision ve Recall'ın harmonik ortalaması (dengesiz veri için önemli)
- ROC-AUC  : Modelin ayırt etme gücü (1.0 = mükemmel)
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
    """Önceki adımda kaydedilen eğitim/test verilerini yükler."""
    X_train = joblib.load(f"{MODELS}/X_train.pkl")
    X_test  = joblib.load(f"{MODELS}/X_test.pkl")
    y_train = joblib.load(f"{MODELS}/y_train.pkl")
    y_test  = joblib.load(f"{MODELS}/y_test.pkl")
    return X_train, X_test, y_train, y_test


def evaluate(name, model, X_test, y_test):
    """
    Test seti üzerinde tahmin yapar ve temel metrikleri hesaplar.
    predict_proba: her sınıf için olasılık döndürür — ROC-AUC için gerekli.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]  # Sahte (1) olasılıkları
    return {
        'Model'    : name,
        'Accuracy' : round(accuracy_score(y_test, y_pred), 4),
        'Precision': round(precision_score(y_test, y_pred), 4),
        'Recall'   : round(recall_score(y_test, y_pred), 4),
        'F1'       : round(f1_score(y_test, y_pred), 4),
        'ROC-AUC'  : round(roc_auc_score(y_test, y_prob), 4),
    }


def plot_confusion(model, name, X_test, y_test):
    """
    Confusion Matrix (Karışıklık Matrisi) çizer.
    - Sol üst: Gerçek → Gerçek tahmin (doğru negatif)
    - Sağ alt: Sahte → Sahte tahmin (doğru pozitif)
    - Sağ üst: Gerçek → Sahte tahmin (yanlış pozitif / False Positive)
    - Sol alt: Sahte → Gerçek tahmin (kaçırılan sahte / False Negative)
    """
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Gerçek', 'Sahte'],
                yticklabels=['Gerçek', 'Sahte'], ax=ax)
    ax.set_title(f'Confusion Matrix — {name}', pad=12)
    ax.set_ylabel('Gerçek Etiket')
    ax.set_xlabel('Tahmin Edilen')
    plt.tight_layout()
    fname = name.lower().replace(' ', '_')
    plt.savefig(f"{FIGURES}/cm_{fname}.png", dpi=150)
    plt.close()


def plot_comparison(results_df):
    """
    Tüm modellerin metriklerini yan yana çubuk grafikte karşılaştırır.
    En iyi model kolayca görülür.
    """
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']
    x = np.arange(len(metrics))
    width = 0.25  # Her modelin çubuk genişliği
    colors = ['#4C72B0', '#55A868', '#DD8452']

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (_, row) in enumerate(results_df.iterrows()):
        vals = [row[m] for m in metrics]
        ax.bar(x + i * width, vals, width, label=row['Model'], color=colors[i], edgecolor='white')

    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Skor')
    ax.set_title('Model Karşılaştırması', fontsize=13, pad=12)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{FIGURES}/05_model_comparison.png", dpi=150)
    plt.close()
    print("Kaydedildi: 05_model_comparison.png")


def plot_top_features(model, tfidf, top_n=20):
    """
    Lojistik Regresyon katsayılarına göre en ayırt edici kelimeleri gösterir.
    Pozitif katsayı → sahte ilanı işaret eder
    Negatif katsayı → gerçek ilanı işaret eder
    """
    if not hasattr(model, 'coef_'):
        return  # Sadece lineer modellerde katsayı var
    feature_names = tfidf.get_feature_names_out()
    n_tfidf = len(feature_names)
    # Yalnızca TF-IDF katsayılarını al (yapısal özellikler hariç)
    coef = model.coef_[0][:n_tfidf]
    top_fake = np.argsort(coef)[-top_n:][::-1]  # En büyük katsayılar → sahte
    top_real = np.argsort(coef)[:top_n]          # En küçük katsayılar → gerçek

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, indices, title, color in [
        (axes[0], top_fake, f'Sahte ilanları işaret eden {top_n} kelime', '#DD8452'),
        (axes[1], top_real, f'Gerçek ilanları işaret eden {top_n} kelime', '#4C72B0'),
    ]:
        words = [feature_names[i] for i in indices]
        scores = [abs(coef[i]) for i in indices]
        ax.barh(words[::-1], scores[::-1], color=color, edgecolor='white')
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('|Katsayı|')
        ax.spines[['top', 'right']].set_visible(False)

    plt.suptitle('Lojistik Regresyon — En Önemli Özellikler', fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(f"{FIGURES}/06_top_features.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Kaydedildi: 06_top_features.png")


def run_modeling():
    """Model eğitim pipeline'ını çalıştırır."""
    X_train, X_test, y_train, y_test = load_data()
    tfidf = joblib.load(f"{MODELS}/tfidf.pkl")

    # --- Model Tanımları ---
    models = {
        'Lojistik Regresyon': LogisticRegression(
            max_iter=1000,          # Yakınsama için maksimum iterasyon
            class_weight='balanced', # Sınıf ağırlıklarını otomatik dengele
            random_state=42
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=200,        # 200 karar ağacı
            class_weight='balanced',
            random_state=42,
            n_jobs=-1                # Tüm CPU çekirdeklerini kullan
        ),
        'Naive Bayes': MultinomialNB(
            alpha=0.1                # Laplace düzeltme katsayısı
        ),
    }

    results = []
    for name, model in models.items():
        print(f"\n--- {name} eğitiliyor... ---")
        model.fit(X_train, y_train)  # Model eğitimi
        metrics = evaluate(name, model, X_test, y_test)
        results.append(metrics)
        plot_confusion(model, name, X_test, y_test)
        # Eğitilmiş modeli kaydet
        joblib.dump(model, f"{MODELS}/{name.lower().replace(' ', '_')}.pkl")
        # Detaylı sınıflandırma raporu
        print(classification_report(y_test, model.predict(X_test), target_names=['Gerçek', 'Sahte']))

    # --- Sonuçları Karşılaştır ---
    results_df = pd.DataFrame(results)
    print("\n" + "=" * 60)
    print("MODEL KARŞILAŞTIRMA TABLOSU")
    print("=" * 60)
    print(results_df.to_string(index=False))
    results_df.to_csv("outputs/model_results.csv", index=False)

    plot_comparison(results_df)

    # En iyi Lojistik Regresyon modeliyle özellik önem grafiği
    lr_model = joblib.load(f"{MODELS}/lojistik_regresyon.pkl")
    plot_top_features(lr_model, tfidf)

    # F1 skoruna göre en iyi modeli belirle
    best = results_df.loc[results_df['F1'].idxmax(), 'Model']
    print(f"\nEn iyi model (F1'e göre): {best}")
    return results_df


if __name__ == "__main__":
    run_modeling()
