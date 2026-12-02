# Makine Ogrenmesi Modelleri ile DDoS Saldiri Tespiti

YZL-405 dersi donem projesi (Part 2) kapsaminda ag akisi verileri uzerinden DDoS ve DoS saldirilarini yuksek dogruluk ve dusuk gecikme ile tespit etmek icin gelistirilmistir.

## Klasor Yapisi

- `data/`: CIC-IDS2017 CSV dosyalarinin eklendigi klasor (boyut siniri nedeniyle GitHub reposuna dahil edilmemistir).
- `src/preprocess.py`: Veri temizleme, sizinti onleme, train/test ayrimi, eksik veri yonetimi, olceklendirme, oznitelik secimi ve SMOTE.
- `src/models.py`: 7 makine ogrenmesi modelinin egitimi, siniflandirma metrikleri ve 1000 akis basina gecikme (ms) olcumu.
- `src/evaluate.py`: Mimari akis semasi, model karsilastirma, karmasiklik matrisi, oznitelik onemi ve SHAP grafikleri.
- `main.py`: Tum sureci bastan sona calistiran ana betik.
- `outputs/`: Otomatik uretilen CSV tablolari, `rapor_ozet.txt` ve 300 DPI grafikler.

## Veri Seti

Deneylerde Kaggle uzerinden indirilen **CIC-IDS2017** veri setinin asagidaki dosyalari kullanilmistir:
- `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`
- `Wednesday-workingHours.pcap_ISCX.csv`

Bu iki CSV dosyasini `data/` klasorunun icine yerlestirmeniz yeterlidir.

## VS Code ile Calistirma

1. Klasoru VS Code ile acin (`File -> Open Folder`).
2. `Cmd + Shift + P` ile Komut Paletini acip `Python: Create Environment` -> `Venv` -> Python 3 secin ve `requirements.txt` kutusunu isaretleyin.
3. Paketler kurulunca `main.py` dosyasini acip sag ustteki Calistir (Run) butonuna basin.

Alternatif olarak terminalden:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```
