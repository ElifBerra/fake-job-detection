# fake-job-detection
Fake job posting detection using ML - EMSCAD dataset

## Calistirma

```powershell
pip install -r requirements.txt
python -m streamlit run app.py
```

`data/fake_job_postings.csv` dosyasi Kaggle'dan indirilmelidir.
Modeller yoksa once `src/` altindaki adimlar sirayla calistirilir.

## Arayuz

- **Yeni Analiz**: ilan bilgilerini gir, sonucu gor
- **Sorgu Gecmisi**: gecmis sorgular sohbet gorunumunde (SQLite, `data/history.db`)
- **Veri Seti**: veri setini filtrele, incele ve grafiklerini gor
- **Model Performansi**: uc test senaryosu, esik analizi, hata ornekleri, sizinti kontrolleri (`python -m src._07_evaluation`)
- **Proje Ozeti**: yontem, tasarim kararlari ve her kararin kanitina baglanti

## Dosya yapisi

| Dosya | Gorevi |
|---|---|
| `app.py` | Sayfa duzeni ve sol menu |
| `views/` | Uc sayfa ve ortak bilesenler |
| `src/model_service.py` | Modelleri yukler, tahmin yapar |
| `src/history_db.py` | Sorgu gecmisi veritabani |
| `src/_01` ... `_06` | Veri isleme ve model egitimi adimlari |
