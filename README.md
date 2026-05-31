# SMSML_Christian

Repositori tugas Dicoding SMSML.

## Kriteria 2 - Membangun Model

Folder: `Membangun_model/`

File utama:
- `modelling.py`
- `modelling_tuning.py`
- `bank_transactions_data_preprocessing.csv`
- `requirements.txt`
- `DagsHub.txt`

Menjalankan (MLflow lokal):
```powershell
python Membangun_model\modelling.py
python Membangun_model\modelling_tuning.py
mlflow ui --backend-store-uri ./mlruns
```

## Kriteria 4 - Monitoring dan Logging

Folder: `Monitoring_dan_logging/`

Dependensi monitoring:
```powershell
pip install -r Monitoring_dan_logging\requirements.txt
```

Script utama:
- `3.prometheus_exporter.py`
- `7.inference.py`

Catatan:
- Prometheus berjalan lokal.
- Grafana berjalan lokal.
- Model serving menggunakan Docker image (`kriznoob/workflow-ci`).
