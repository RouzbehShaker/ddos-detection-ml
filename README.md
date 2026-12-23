# Gerçek Zamanlı Çok Sınıflı DDoS Saldırı Tespiti ve Engelleme (CIC-IDS2017)

**Ders:** YZL-405 Dönem Projesi  
**Öğrenci:** Rouzbeh Shaker (230206917) — OSTİM Teknik Üniversitesi, Bilgisayar Mühendisliği  

## Proje Özeti
Bu proje, **CIC-IDS2017** (Çarşamba DoS + Cuma DDoS akışları, 918.448 ham kayıt) veri seti üzerinde veri sızıntısından arındırılmış, 6 sınıflı (`BENIGN`, `DDoS`, `DoS GoldenEye`, `DoS Hulk`, `DoS Slowhttptest`, `DoS slowloris`) makine öğrenmesi tabanlı bir DDoS tespit ve güven eşiği tabanlı engelleme karar sistemi sunar.

### Temel Özellikler
- **Sıfır Veri Sızıntısı:** Tüm ön işleme adımları (medyan doldurma, **Extra Trees** ile Top-20 öznitelik seçimi, `StandardScaler` ve `SMOTE`) yalnızca `%80` eğitim bölünmesi üzerinde öğrenilip `%20` test setine uygulanır.
- **8 Model Pareto Hız–Başarım Analizi:** `HistGradientBoosting`, `LightGBM`, `Random Forest`, `Extra Trees`, `Decision Tree`, `KNN (k=5)`, `MLP (Neural Net)` ve `Linear SVM` modelleri aynı bölünmede doğruluk, Makro F1, ROC-AUC ve 1000 akış başına CPU gecikmesi (ms) açısından kıyaslanır.
- **Modelden Bağımsız Açıklanabilirlik:** Test seti üzerinde 5 tekrarlı **Permütasyon Öznitelik Önemi (Permutation Importance)** ile karar göstergeleri doğrulanır.
- **Canlı Engelleme Güven Eşiği Optimizasyonu:** `0.50`–`0.98` arasındaki olasılık eşikleri analiz edilerek, **0.90 eşiğinde %99,79 saldırı engelleme** korunurken normal trafikteki yanlış engelleme oranı **%0,05** (2000 akışta 1) seviyesine düşürülür.

## Temel Sonuçlar (Test Seti: 10.123 Akış)

| Model | Doğruluk (%) | Makro F1 (%) | ROC-AUC (%) | Eğitim (sn) | Gecikme (ms / 1000 akış) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoosting** | **99.72** | **99.66** | **99.98** | **3.84** | **31.38** |
| LightGBM | 99.70 | 99.62 | 99.99 | 10.82 | 52.97 |
| Random Forest | 99.62 | 99.56 | 99.96 | 11.84 | 68.86 |
| Extra Trees | 99.53 | 99.46 | 99.92 | 6.42 | 81.42 |
| Decision Tree | 99.53 | 99.43 | 99.68 | 0.66 | 0.44 |
| KNN (k=5) | 98.97 | 98.98 | 99.83 | 0.004 | 267.84 |
| MLP (Neural Net) | 96.14 | 96.39 | 99.85 | 10.35 | 1.91 |
| Linear SVM | 90.86 | 90.51 | 98.89 | 22.04 | 7.30 |

## Proje Klasör Yapısı
```text
ddos-detection-ml/
├── main.py                # Ana çalıştırma betiği
├── requirements.txt       # Python kütüphane bağımlılıkları
├── README.md              # Proje dokümantasyonu
├── src/
│   ├── __init__.py
│   ├── preprocess.py      # Veri yükleme, temizleme, Extra Trees Top-20, SMOTE
│   ├── models.py          # 8 modelin eğitimi, değerlendirme ve gecikme ölçümü
│   └── evaluate.py        # Pareto, Karmaşıklık Matrisi, Permütasyon Önemi ve Eşik grafikleri
└── outputs/               # Üretilen grafikler ve CSV sonuç tabloları
```

## Kurulum ve Çalıştırma
```bash
pip install -r requirements.txt
python main.py
```
`main.py`, yerel `data/` klasöründe CIC-IDS2017 CSV dosyalarını bulamazsa `kagglehub` üzerinden otomatik olarak indirir ve tüm grafik ile tabloları `outputs/` klasörüne kaydeder.
