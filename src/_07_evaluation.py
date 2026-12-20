"""
Adim 7: Iki senaryoda model degerlendirmesi
Egitilmis modeller degistirilmez, sadece test edilir:

1) Dengeli test   : 05 numarali adimdaki test seti (yari sahte, yari gercek)
2) Gercekci test  : ayni sahte ilanlar + gercek hayattaki orana gore
                    cok sayida gercek ilan (sahte orani yaklasik %4)

Iki senaryoda da egitimde kullanilan ilanlar teste alinmaz.
"""

import joblib
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split

MODELS = "outputs/models"
OUTPUT = "outputs/evaluation_results.csv"
STRUCT_COLS = ["telecommuting", "has_company_logo", "has_questions"]
MODEL_FILES = {
    "Random Forest": "random_forest.pkl",
    "Lojistik Regresyon": "lojistik_regresyon.pkl",
    "Naive Bayes": "naive_bayes.pkl",
}


def build_test_sets():
    """Dengeli ve gercekci test setlerini olusturur."""
    balanced = pd.read_csv("data/balanced.csv")
    full = pd.read_csv("data/cleaned_full.csv")

    # 04 numarali adimdaki bolme ayni ayarlarla tekrarlanir
    train, test = train_test_split(
        balanced, test_size=0.2, random_state=42, stratify=balanced["fraudulent"]
    )
    # Kontrol: kayitli test etiketleriyle birebir ayni olmali
    saved = joblib.load(f"{MODELS}/y_test.pkl")
    assert list(test["fraudulent"]) == list(saved), "balanced.csv modellerle uyusmuyor, 02-05 adimlarini yeniden calistirin"

    # Egitimde hic kullanilmamis ilanlar
    unused = full[~full["job_id"].isin(train["job_id"])]

    # Gercek hayattaki oran: temiz veride 1 sahteye kac gercek dusuyor
    ratio = (full["fraudulent"] == 0).sum() / (full["fraudulent"] == 1).sum()
    fake = test[test["fraudulent"] == 1]
    real = unused[unused["fraudulent"] == 0].sample(n=round(len(fake) * ratio), random_state=42)
    realistic = pd.concat([fake, real])

    return {"Dengeli test": test, "Gerçek dağılım testi": realistic}


def to_features(df, tfidf):
    """Ilanlari modelin bekledigi sayisal matrise cevirir."""
    x_text = tfidf.transform(df["text"].fillna(""))
    x_struct = csr_matrix(df[STRUCT_COLS].fillna(0).values)
    return hstack([x_text, x_struct]).tocsr()


def run_evaluation():
    tfidf = joblib.load(f"{MODELS}/tfidf.pkl")
    rows = []

    for scenario, data in build_test_sets().items():
        x = to_features(data, tfidf)
        y = data["fraudulent"]

        for name, file in MODEL_FILES.items():
            model = joblib.load(f"{MODELS}/{file}")
            pred = model.predict(x)
            prob = model.predict_proba(x)[:, 1]
            # tn: dogru gercek, fp: yanlis alarm, fn: kacan sahte, tp: yakalanan sahte
            tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
            rows.append({
                "Senaryo": scenario,
                "Model": name,
                "Gerçek ilan": int((y == 0).sum()),
                "Sahte ilan": int((y == 1).sum()),
                "Yakalanan sahte": int(tp),
                "Kaçan sahte": int(fn),
                "Yanlış alarm": int(fp),
                "Accuracy": round(accuracy_score(y, pred), 3),
                "Precision": round(precision_score(y, pred), 3),
                "Recall": round(recall_score(y, pred), 3),
                "F1": round(f1_score(y, pred), 3),
                "ROC-AUC": round(roc_auc_score(y, prob), 3),
            })

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT, index=False)
    print(results.to_string(index=False))
    print(f"\nKaydedildi: {OUTPUT}")


if __name__ == "__main__":
    run_evaluation()
