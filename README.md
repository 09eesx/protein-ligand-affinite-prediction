# NEO-DOCK

NEO-DOCK, protein-ligand binding affinity tahmini icin veri hazirlama, model egitimi, analiz ve demo web arayuzunu tek repoda toplayan bir calisma alanidir.

## Dizin Yapisi

```text
.
├─ web/                       # Vite tabanli demo arayuz
├─ python/
│  ├─ data_processing/        # Veri hazirlama scriptleri
│  ├─ training/               # Egitim ve benchmark scriptleri
│  ├─ inference/              # Inference ve viewer Python kodu
│  └─ analysis/               # Analiz scriptleri
├─ datasets/
│  ├─ raw/                    # Ham dataset kaynaklari
│  └─ processed/              # Islenmis datasetler
├─ artifacts/
│  ├─ models/                 # Checkpoint ve model artifactlari
│  ├─ analysis/               # Analiz ciktilari ve raporlar
│  └─ exports/                # CSV/JSON export dosyalari
├─ docs/                      # GitHub icin ek dokumantasyon
├─ scripts/                   # Yardimci scriptler
└─ .github/workflows/         # CI tanimlari
```

## Ana Giris Noktalari

- `python/inference/viewer_ui/infer_binding.py`: inference entrypoint
- `python/training/model_trains/benchmark_models.py`: model benchmark akisi
- `python/training/model_trains/tune_models.py`: hiperparametre arama
- `python/training/model_trains/ensemble_models.py`: ensemble denemeleri
- `python/training/model_trains/training_pipeline.py`: uc uca pipeline
- `python/data_processing/data/`: veri hazirlama scriptleri
- `web/`: demo dashboard, public viewer dosyalari ve Vite config

## Web Arayuzu

Frontend Vite uzerinden `web/` klasorunden calisir:

```powershell
npm install
npm run dev
```

Build cikti klasoru `dist/` olmaya devam eder:

```powershell
npm run build
```

## Inference Komutu

Yeni yapiya gore arayuz/servis tarafinin kullanmasi gereken komut:

```powershell
python -m python.inference.viewer_ui.infer_binding --pt-path datasets/processed/dataset_pdbbind_refined/processed_data/final/pdbbind_refined_dataset.pt --model-path artifacts/models/saved_models/gat_benchmark_best.pt --sample-index 0 --output-format json
```

## Python Tarafi Gereksinimler

Ortamda tipik olarak su paketler gerekir:

- `torch`
- `torch_geometric`
- `numpy`

Veri hazirlama scriptleri icin `python/data_processing/data/requirements.txt` dosyasini da dikkate alin.

## Egitim ve Degerlendirme

Held-out test split degerlendirmesi:

```powershell
python -m python.training.model_trains.evaluate_test_split --pt-path datasets/processed/dataset_pdbbind_refined/processed_data/final/pdbbind_refined_dataset.pt --model-path artifacts/models/saved_models/gat_benchmark_best.pt --label-stats-path datasets/processed/dataset_pdbbind_refined/processed_data/label_stats.json --output-dir test_split_report_gat
```

Kayitli checkpoint karsilastirmasi:

```powershell
python -m python.training.model_trains.benchmark_saved_models --pt-path datasets/processed/dataset_pdbbind_refined/processed_data/final/pdbbind_refined_dataset.pt --models-dir artifacts/models/saved_models --label-stats-path datasets/processed/dataset_pdbbind_refined/processed_data/label_stats.json --output-dir benchmark_report
```

## GitHub Notlari

- Buyuk dataset, checkpoint, cache ve build ciktilari `.gitignore` ile dislanmistir.
- `artifacts/` ve `datasets/` altinda klasor yapisi korunur; gerekli gorulurse daha sonra `Git LFS` ile yonetilebilir.
- Mevcut dosyalar silinmeden yeniden siniflandirilmistir.

Ek yol haritasi ve klasor aciklamalari icin [docs/project-structure.md](/c:/Users/RDC%20Partner/Desktop/protein-ligand-affinity-without/docs/project-structure.md) dosyasina bak.
