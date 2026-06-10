# GitHub Share Checklist

Bu repo GitHub'a gonderilirken kod ve dokumantasyon gidecek, buyuk veri ve artifact klasorleri gitmeyecek.

## GitHub'a Gitmeyecekler

- `datasets/raw/`
- `datasets/processed/`
- `artifacts/models/`
- `artifacts/analysis/`
- `artifacts/exports/`
- `web/public/PDBbind_v2020_refined/`
- `web/public/analysis/`
- `web/public/metrics/`
- `web/public/pdbbind_medical_results_top.json`
- `web/public/pdbbind_medical_results_top.csv`
- `node_modules/`
- `dist/`
- `.cache/`
- `archive/`

## Ekip Ile Ayrica Paylasilmasi Gerekenler

- Ham PDBbind veri seti
  - `datasets/raw/PDBbind_v2020_refined/`
- Islenmis datasetler
  - `datasets/processed/dataset_pdbbind_refined/`
- Kayitli model checkpointleri
  - `artifacts/models/saved_models/`
  - `artifacts/models/models/`
- Analiz ciktilari ve benchmark raporlari
  - `artifacts/analysis/`
- Browser demo icin public analysis kopyalari
  - `web/public/analysis/`
  - `web/public/metrics/`
- Export JSON/CSV dosyalari
  - `artifacts/exports/`

## Ekip Arkadaslarinin Kurmasi Gerekenler

Python bagimliliklari:

```powershell
pip install -r requirements.txt
```

Frontend bagimliliklari:

```powershell
npm install
```

## Not

Viewer tarafi yapisal dosyalari artik `/structures/...` route'u ile `datasets/raw/PDBbind_v2020_refined/` altindan okur. Bu nedenle dataset klasoru yoksa molecular viewer tam calismaz.
