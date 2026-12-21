"""
Adim 7: Uc senaryoda model degerlendirmesi + guvenilirlik kontrolleri
Egitilmis modeller degistirilmez, sadece test edilir:

1) Dengeli test   : 05 numarali adimdaki test seti (yari sahte, yari gercek)
2) Gercekci test  : ayni sahte ilanlar + gercek hayattaki orana gore
                    cok sayida gercek ilan (sahte orani yaklasik %4)
3) Benzersiz test : gercekci testten, egitimdeki bir ilana cok benzeyenler cikarilir

Uc senaryoda da egitimde kullanilan ilanlar teste alinmaz.
Uretilen dosyalar:
- outputs/evaluation_results.csv : metrik tablosu
- outputs/evaluation_info.json   : kontroller, esik analizi, hata ornekleri
- outputs/demo_examples.json     : arayuzdeki hazir ornek ilanlar

BU DOSYADA NE VAR:
- build_test_sets      : dengeli test (269) ve gercek dagilim testi (134 sahte + 2969 gercek) kurar
- metrics_row          : bir model ve bir test icin tum metrikleri hesaplar
- threshold_table      : karar esigi 0.1 ... 0.9 iken precision / recall / F1 / yanlis alarm
- similarity_to_train  : her test ilaninin egitimdeki en benzer ilana benzerligi (kosinus)
- leakage_checks       : veri sizintisi kontrolleri (ayni ilan numarasi, ayni metin, TF-IDF kontrolu, yakin kopya orani)
- error_examples       : en kotu yanlis alarmlar ve kacan sahteler
- demo_examples        : arayuzdeki 3 hazir ornek (sahte, gercek, sinirda)
- run_evaluation       : hepsini calistirir, outputs/ altina csv ve json yazar

HANGI TEST NEYE GORE?
- Dengeli test      : 04. adimdaki 269 ilanlik TEST seti (134 sahte, 135 gercek). Gercek ilanlar undersampling ile secilmisti.
- Gercek dagilim    : ayni 134 test sahtesi + temiz veriden, EGITIMDE KULLANILMAMIS 2969 gercek ilan (gercek hayat orani, ~%4 sahte).
                      Test setine undersampling uygulanmadi.
- Benzersiz ilan    : gercek dagilim testinden, egitimdeki bir ilana %90+ benzeyenler cikarilir (93 sahte + 2748 gercek).
- HAM veriyle test yapilmadi: ham veride birebir ayni tekrar ilanlar var (2001); bunlar egitim ve teste dagilip sonucu sisirirdi.
  Tum testler TEMIZLENMIS veri uzerindedir.

KARAR ESIGI: uygulamada esik Yeni Analiz sayfasindan ayarlanir (varsayilan 0.5, bkz. model_service.predict).
Buradaki esik analizi "esigi degistirsek ne olur" tablosunu uretir; F1'e gore en iyi esikler bu tablodan okunur.
Bu esikler test seti uzerinde secildigi icin biraz iyimserdir (ayri bir dogrulama seti kullanilmadi).

HATA ORNEKLERI NEDEN SADECE RANDOM FOREST? Uygulamanin varsayilan modeli o; sayfa kisa kalsin diye tek model secildi.
Diger modellerin hatalari farkli olabilir.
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

# Egitilmis modellerin ve TF-IDF'in kayitli oldugu klasor
MODELS = "outputs/models"
# Model adi -> kayitli dosya adi
MODEL_FILES = {
    "Random Forest": "random_forest.pkl",
    "Lojistik Regresyon": "lojistik_regresyon.pkl",
    "Naive Bayes": "naive_bayes.pkl",
}
# Denenecek karar esikleri: 0.1, 0.2, ... 0.9
THRESHOLDS = [round(t, 2) for t in np.arange(0.1, 0.95, 0.1)]
# 0.90: elle secilen siki bir sinir (1.0 = birebir ayni, 0.90 = cok buyuk olcude ayni kelimeler). Ayarlanmadi.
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
    # Temiz veride 1 sahteye kac gercek ilan dusuyor (14.890 / 672 = ~22). Test sahteleri bu oranla carpilarak
    # gercek hayattaki dagilima yakin bir test seti kurulur.
    ratio = (full["fraudulent"] == 0).sum() / (full["fraudulent"] == 1).sum()
    fake = test[test["fraudulent"] == 1]
    # Gercek ilanlar yalnizca EGITIMDE KULLANILMAMIS olanlardan secilir (model onlari hic gormedi).
    # random_state=42: sabit tohum; her calistirmada ayni rastgele secim/sonuc cikar (tekrarlanabilirlik). 42'nin ozel bir anlami yok, yazilimda yaygin bir gelenek; ayarlanarak secilmedi.
    real = unused[unused["fraudulent"] == 0].sample(n=round(len(fake) * ratio), random_state=42)
    realistic = pd.concat([fake, real])

    sizes = {"raw": len(pd.read_csv("data/fake_job_postings.csv", usecols=["job_id"])),
             "cleaned": len(full), "balanced": len(balanced)}
    return train, {"Dengeli test": test, "Ger\u00e7ek da\u011f\u0131l\u0131m testi": realistic}, sizes


def metrics_row(scenario, name, y, pred, prob):
    """Bir model ve bir test seti icin tum metrikleri hesaplar."""
    # tn: dogru gercek, fp: yanlis alarm, fn: kacan sahte, tp: yakalanan sahte
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "Senaryo": scenario,
        "Model": name,
        "Ger\u00e7ek ilan": int((y == 0).sum()),
        "Sahte ilan": int((y == 1).sum()),
        "Yakalanan sahte": int(tp),
        "Ka\u00e7an sahte": int(fn),
        "Yanl\u0131\u015f alarm": int(fp),
        "Do\u011fru ger\u00e7ek": int(tn),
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


# n=3: her iki hata turunden en kotu 3 ornek gosterilir.
def error_examples(data, prob, n=3):
    """En kotu yanlis alarmlar ve kacan sahteler (kisa ozetleriyle)."""
    data = data.assign(prob=prob)

    def pack(rows):
        return [{"title": r["title"], "prob": round(float(r["prob"]), 2),
                 # [:220]: ilanin ilk 220 karakteri onizleme olarak saklanir.
                 "snippet": str(r["text"])[:220].replace("\n", " ")} for _, r in rows.iterrows()]

    false_pos = data[data["fraudulent"] == 0].nlargest(n, "prob")
    false_neg = data[data["fraudulent"] == 1].nsmallest(n, "prob")
    return {"false_positives": pack(false_pos), "false_negatives": pack(false_neg)}


def demo_examples(data, prob):
    """Arayuz icin test setinden uc hazir ilan: sahte, gercek, sinirda."""
    data = data.assign(prob=prob)
    # 2500 karakter altindaki ilanlar secilir: formda rahat gorunsun (sadece demo icin).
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
    # 'Sinirda' = Random Forest'in sahte olasiligi 0.5'e en yakin olan ilan (model kararsiz). Gercek sinifina bakilmaz;
    # bu ilan 0.50 cikti. Tam 0.5'te model 'gercek' der (sahte demek icin olasilik 0.5'ten buyuk olmali),
    # bu yuzden ekranda 'gercek' sonucu gorulur.
    border = data.iloc[(data["prob"] - 0.5).abs().argsort()[:1]].iloc[0]
    return [pick(fake, "Sahte \u00f6rnek"), pick(real, "Ger\u00e7ek \u00f6rnek"), pick(border, "S\u0131n\u0131rda \u00f6rnek")]


def run_evaluation():
    """Uc test senaryosunu tum modellerle calistirir ve sonuc dosyalarini yazar."""
    # Egitimde ogrenilmis TF-IDF ve test setleri hazirlanir
    tfidf = joblib.load(f"{MODELS}/tfidf.pkl")
    train, test_sets, sizes = build_test_sets()
    realistic = test_sets["Ger\u00e7ek da\u011f\u0131l\u0131m testi"]
    # Her gercekci test ilaninin egitimdeki en benzer ilana benzerligi
    similarity = similarity_to_train(train, realistic, tfidf)

    # Ucuncu senaryo: egitimdekine cok benzeyen ilanlar testten cikarilir
    test_sets["Benzersiz ilan testi"] = realistic[similarity < SIMILARITY_LIMIT]

    # rows: metrik tablosu satirlari, thresholds: modele gore esik analizi
    rows, thresholds = [], {}
    # info: arayuzde gosterilecek kontroller, esik analizi ve hata ornekleri
    info = {"checks": leakage_checks(train, realistic, similarity, tfidf, sizes)}

    for scenario, data in test_sets.items():
        # Test ilanlari egitimdekiyle ayni yontemle sayisal matrise cevrilir
        x = to_matrix(data, tfidf)
        y = data["fraudulent"].to_numpy()

        for name, file in MODEL_FILES.items():
            model = joblib.load(f"{MODELS}/{file}")
            prob = model.predict_proba(x)[:, 1]   # sahte olma olasiligi
            rows.append(metrics_row(scenario, name, y, model.predict(x), prob))

            # Esik analizi, hata ornekleri ve hazir ornekler yalnizca gercek dagilim testinden uretilir
            if scenario == "Ger\u00e7ek da\u011f\u0131l\u0131m testi":
                thresholds[name] = threshold_table(y, prob)
                # Hata ve demo ornekleri yalnizca Random Forest'tan alinir (uygulamanin varsayilan modeli).
                if name == "Random Forest":
                    info["errors"] = error_examples(data, prob)
                    examples = demo_examples(data, prob)

    info["thresholds"] = thresholds
    # Metrik tablosu CSV, diger sonuclar JSON olarak kaydedilir (arayuz bunlari okur)
    results = pd.DataFrame(rows)
    results.to_csv("outputs/evaluation_results.csv", index=False)
    for path, content in [("outputs/evaluation_info.json", info), ("outputs/demo_examples.json", examples)]:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(content, f, indent=1)

    # Ozet cikti
    print(results.drop(columns=["Ger\u00e7ek ilan", "Sahte ilan"]).to_string(index=False))
    print("\nKontroller:", json.dumps(info["checks"]))
    print("Ornekler:", [(e["label"], e["rf_prob"], e["title"][:30]) for e in examples])


# Dosya dogrudan calistirilirsa degerlendirmeyi calistir
if __name__ == "__main__":
    run_evaluation()
