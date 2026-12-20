"""
Tüm adımları sırayla çalıştır.
Proje kök dizininden:  python src/run_all.py
"""

import sys
import os

# Proje kökünü path'e ekle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def step(title):
    print(f"\n{'='*60}\n{title}\n{'='*60}")

step("ADIM 1: Veri Yükleme ve İlk İnceleme")
from src._01_data_loading import load_data, report
df = load_data()
report(df)

step("ADIM 2: Veri Temizleme + Undersampling")
from src._02_cleaning import clean_pipeline
df_full, df_balanced = clean_pipeline()

step("ADIM 3: EDA ve Görselleştirme")
from src._03_eda import run_eda
run_eda()

step("ADIM 4: Özellik Mühendisliği")
from src._04_feature_engineering import build_features
build_features()

step("ADIM 5: Model Eğitimi ve Karşılaştırma")
from src._05_modeling import run_modeling
run_modeling()

step("ADIM 6: K-Means Kümeleme")
from src._06_clustering import run_clustering
run_clustering()

step("ADIM 7: Test Senaryolari ve Guvenilirlik Kontrolleri")
from src._07_evaluation import run_evaluation
run_evaluation()

print("\n" + "="*60)
print("TÜM ADIMLAR TAMAMLANDI")
print("="*60)
print("Görseller : outputs/figures/")
print("Modeller  : outputs/models/")
print("Sonuçlar  : outputs/model_results.csv")
