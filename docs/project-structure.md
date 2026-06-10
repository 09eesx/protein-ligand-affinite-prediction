# Project Structure

## Amac

Bu repo GitHub'da daha okunabilir olsun diye kod, veri ve artifact alanlari ayrildi.

## Siniflandirma

- `web/`: yayinlanabilir veya demo amacli arayuz dosyalari
- `python/data_processing/`: veri donusum ve graph uretim scriptleri
- `python/training/`: egitim, tuning, benchmark ve evaluation scriptleri
- `python/inference/`: inference ve viewer ile ilgili Python kodu
- `python/analysis/`: analiz ureten Python scriptleri
- `datasets/raw/`: ham veri kaynaklari
- `datasets/processed/`: islenmis datasetler
- `artifacts/models/`: checkpoint ve model dosyalari
- `artifacts/analysis/`: pdf, png, csv rapor ciktilari
- `artifacts/exports/`: servis veya dashboard export dosyalari
- `scripts/`: yardimci Node veya shell scriptleri
- `archive/`: repoda tutulmasi zorunlu ama aktif akista kullanilmayan dosyalar

## Kural

- Kodu `web/` veya `python/` altina koy.
- Buyuk binary ve ciktilari `artifacts/` veya `datasets/` altina koy.
- Kok dizine yalnizca repo metadata ve ana giris dosyalari gelsin.
