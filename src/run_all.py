"""
Tum adimlari sirayla calistir.
Proje kok dizininden:  python src/run_all.py

BU DOSYA: 7 adimin hepsini sirayla calistirir (01 yukle, 02 temizle+dengele, 03 grafik, 04 ozellik, 05 model, 06 kumeleme, 07 degerlendirme).
"""

import sys
import os

# Proje kokunu path'e ekle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def step(title):
    """Her adimin basina bir baslik yazdirir."""
    print(f"\n{'='*60}\n{title}\n{'='*60}")


# Her adim kendi dosyasindan alinip sirayla calistirilir
step("ADIM 1: Veri Y\u00fckleme ve \u0130lk \u0130nceleme")
from src._01_data_loading import load_data, report
df = load_data()
report(df)

step("ADIM 2: Veri Temizleme + Undersampling")
from src._02_cleaning import clean_pipeline
clean_pipeline()

step("ADIM 3: EDA ve G\u00f6rselle\u015ftirme")
from src._03_eda import run_eda
run_eda()

step("ADIM 4: \u00d6zellik M\u00fchendisli\u011fi")
from src._04_feature_engineering import build_features
build_features()

step("ADIM 5: Model E\u011fitimi ve Kar\u015f\u0131la\u015ft\u0131rma")
from src._05_modeling import run_modeling
run_modeling()

step("ADIM 6: K-Means K\u00fcmeleme")
from src._06_clustering import run_clustering
run_clustering()

step("ADIM 7: Test Senaryolari ve Guvenilirlik Kontrolleri")
from src._07_evaluation import run_evaluation
run_evaluation()

print("\n" + "="*60)
print("T\u00dcM ADIMLAR TAMAMLANDI")
print("="*60)
print("G\u00f6rseller : outputs/figures/")
print("Modeller  : outputs/models/")
print("Sonu\u00e7lar  : outputs/model_results.csv")
