"""
Adim 7: Iki senaryoda model degerlendirmesi + guvenilirlik kontrolleri
Egitilmis modeller degistirilmez, sadece test edilir:

1) Dengeli test   : 05 numarali adimdaki test seti (yari sahte, yari gercek)
2) Gercekci test  : ayni sahte ilanlar + gercek hayattaki orana gore
                    cok sayida gercek ilan (sahte orani yaklasik %4)

Iki senaryoda da egitimde kullanilan ilanlar teste alinmaz.
Uretilen dosyalar:
- outputs/evaluation_results.csv : metrik tablosu
- outputs/evaluation_info.json   : kontroller, esik analizi, hata ornekleri
- outputs/demo_examples.json     : arayuzdeki hazir ornek ilanlar
"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from src._04_feature_engineering import TFIDF_PARAMS, split_data, to_matrix

MODELS = "outputs/models"
MODEL_FILES = {
    "Random Forest": "random_forest.pkl",
    "Lojistik Regresyon": "lojistik_regresyon.pkl",
    "Naive Bayes": "naive_bayes.pkl",
}
THRESHOLDS = [round(t, 2) for t in np.arange(0.1, 0.95, 0.1)]
SIMILARITY_LIMIT = 0.90   # bu degerin ustu "neredeyse ayni ilan" sayilir


def build_test_sets():
    """Dengeli ve gercekci test setlerini olusturur; egitim setini de dondurur."""
    balanced = pd.read_csv("data/balanced.csv")
    full = pd.read_csv("data/cleaned_full.csv")

    # 04 numarali adimdaki bolme ayni fonksiyonla tekrarlanir
    train, test = split_data(balanced)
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

    sizes = {"raw": len(pd.read_csv("data/fake_job_postings.csv", usecols=["job_id"])),
             "cleaned": len(full), "balanced": len(balanced)}
    return train, {"Dengeli test": test, "Gerçek dağılım testi": realistic}, sizes


def metrics_row(scenario, name, y, pred, prob):
    """Bir model ve bir test seti icin tum metrikleri hesaplar."""
    # tn: dogru gercek, fp: yanlis alarm, fn: kacan sahte, tp: yakalanan sahte
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "Senaryo": scenario,
        "Model": name,
        "Gerçek ilan": int((y == 0).sum()),
        "Sahte ilan": int((y == 1).sum()),
        "Yakalanan sahte": int(tp),
        "Kaçan sahte": int(fn),
        "Yanlış alarm": int(fp),
        "Doğru gerçek": int(tn),
        "Accuracy": round(accuracy_score(y, pred), 3),
        "Precision": round(precision_score(y, pred), 3),
        "Recall": round(recall_score(y, pred), 3),
        "F1": round(f1_score(y, pred), 3),
        "ROC-AUC": round(roc_auc_score(y, prob), 3),
        "PR-AUC": round(average_precision_score(y, prob), 3),
    }


def threshold_table(y, prob):
    """Karar esigi degisince precision / recall / yanlis alarm nasil degisir."""
    rows = []
    for t in THRESHOLDS:
        # ">" kullanilir: model tam 0.5 olasiligi "gercek" sayar, 0.5 satiri ana tabloyla ayni cikar
        pred = (prob > t).astype(int)
        rows.append({
            "threshold": t,
            "precision": round(precision_score(y, pred, zero_division=0), 3),
            "recall": round(recall_score(y, pred, zero_division=0), 3),
            "f1": round(f1_score(y, pred, zero_division=0), 3),
            "false_alarms": int(((pred == 1) & (y == 0)).sum()),
            "missed_fakes": int(((pred == 0) & (y == 1)).sum()),
        })
    return rows


def similarity_to_train(train, data, tfidf):
    """
    Her test ilaninin egitimdeki en benzer ilana kosinus benzerligi (0-1).
    TfidfVectorizer satirlari zaten normalize ettigi icin carpim = kosinus.
    """
    x_train = tfidf.transform(train["text"].fillna(""))
    x_test = tfidf.transform(data["text"].fillna(""))
    return np.asarray((x_test @ x_train.T).max(axis=1).todense()).ravel()


def leakage_checks(train, realistic, best, tfidf, sizes):
    """Veri sizintisi icin otomatik kontroller."""
    # 1) Ayni ilan hem egitimde hem testte var mi (numara ve birebir metin)
    id_overlap = len(set(train["job_id"]) & set(realistic["job_id"]))
    text_overlap = len(set(train["text"]) & set(realistic["text"]))

    # 2) TF-IDF gercekten sadece egitim metniyle mi ogrenildi: ayni ayarlarla
    #    egitim metninden yeniden ogrenip kayitli olanla karsilastirilir
    check = TfidfVectorizer(**TFIDF_PARAMS).fit(train["text"].fillna(""))
    same_vocab = check.vocabulary_ == tfidf.vocabulary_ and np.allclose(check.idf_, tfidf.idf_)

    # 3) Neredeyse ayni ilanlarin orani (best: en yakin egitim ilanina benzerlik)
    is_fake = (realistic["fraudulent"] == 1).to_numpy()

    return {
        "sizes": sizes,
        "train_size": len(train),
        "id_overlap": id_overlap,
        "text_overlap": text_overlap,
        "tfidf_fit_on_train_only": bool(same_vocab),
        "similarity_limit": SIMILARITY_LIMIT,
        "near_duplicate_fake_pct": round(float((best[is_fake] >= SIMILARITY_LIMIT).mean() * 100), 1),
        "near_duplicate_real_pct": round(float((best[~is_fake] >= SIMILARITY_LIMIT).mean() * 100), 1),
    }


def error_examples(data, prob, n=3):
    """En kotu yanlis alarmlar ve kacan sahteler (kisa ozetleriyle)."""
    data = data.assign(prob=prob)

    def pack(rows):
        return [{"title": r["title"], "prob": round(float(r["prob"]), 2),
                 "snippet": str(r["text"])[:220].replace("\n", " ")} for _, r in rows.iterrows()]

    false_pos = data[data["fraudulent"] == 0].nlargest(n, "prob")
    false_neg = data[data["fraudulent"] == 1].nsmallest(n, "prob")
    return {"false_positives": pack(false_pos), "false_negatives": pack(false_neg)}


def demo_examples(data, prob):
    """Arayuz icin test setinden uc hazir ilan: sahte, gercek, sinirda."""
    data = data.assign(prob=prob)
    data = data[data["text"].str.len() < 2500]   # formda rahat gorunsun

    def pick(row, label):
        fill = lambda col: "" if pd.isna(row[col]) else str(row[col])
        return {
            "label": label,
            "true_class": int(row["fraudulent"]),
            "rf_prob": round(float(row["prob"]), 2),
            "title": fill("title"), "location": fill("location"),
            "company_profile": fill("company_profile"), "description": fill("description"),
            "requirements": fill("requirements"), "benefits": fill("benefits"),
            "has_logo": int(row["has_company_logo"]), "has_questions": int(row["has_questions"]),
            "telecommuting": int(row["telecommuting"]),
        }

    fake = data[data["fraudulent"] == 1].nlargest(1, "prob").iloc[0]
    real = data[data["fraudulent"] == 0].nsmallest(1, "prob").iloc[0]
    border = data.iloc[(data["prob"] - 0.5).abs().argsort()[:1]].iloc[0]
    return [pick(fake, "Sahte örnek"), pick(real, "Gerçek örnek"), pick(border, "Sınırda örnek")]


def run_evaluation():
    tfidf = joblib.load(f"{MODELS}/tfidf.pkl")
    train, test_sets, sizes = build_test_sets()
    realistic = test_sets["Gerçek dağılım testi"]
    similarity = similarity_to_train(train, realistic, tfidf)

    # Ucuncu senaryo: egitimdekine cok benzeyen ilanlar testten cikarilir
    test_sets["Benzersiz ilan testi"] = realistic[similarity < SIMILARITY_LIMIT]

    rows, thresholds = [], {}
    info = {"checks": leakage_checks(train, realistic, similarity, tfidf, sizes)}

    for scenario, data in test_sets.items():
        x = to_matrix(data, tfidf)
        y = data["fraudulent"].to_numpy()

        for name, file in MODEL_FILES.items():
            model = joblib.load(f"{MODELS}/{file}")
            prob = model.predict_proba(x)[:, 1]
            rows.append(metrics_row(scenario, name, y, model.predict(x), prob))

            if scenario == "Gerçek dağılım testi":
                thresholds[name] = threshold_table(y, prob)
                if name == "Random Forest":
                    info["errors"] = error_examples(data, prob)
                    examples = demo_examples(data, prob)

    info["thresholds"] = thresholds
    results = pd.DataFrame(rows)
    results.to_csv("outputs/evaluation_results.csv", index=False)
    for path, content in [("outputs/evaluation_info.json", info), ("outputs/demo_examples.json", examples)]:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(content, f, ensure_ascii=False, indent=1)

    print(results.drop(columns=["Gerçek ilan", "Sahte ilan"]).to_string(index=False))
    print("\nKontroller:", json.dumps(info["checks"], ensure_ascii=False))
    print("Ornekler:", [(e["label"], e["rf_prob"], e["title"][:30]) for e in examples])


if __name__ == "__main__":
    run_evaluation()
