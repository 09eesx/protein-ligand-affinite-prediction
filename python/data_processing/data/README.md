# dataset_pdbbind_refined

Bu depo, `PDBbind v2020 refined set` verisini model eğitimi için işlenmiş bir veri setine dönüştürmek amacıyla hazırlanmış Python betiklerini içerir.

Üretilen çıktı üç farklı temsil biçimini bir araya getirir:

- ECFP / Morgan fingerprint vektörleri
- Ligand tabanlı GNN graph'ları
- Protein-ligand etkileşimlerini içeren GAT graph'ları

Son adımda bunların tamamı tek bir `.pt` dosyasında birleştirilir.

## İçerik

- `data_normalization_and_save.py`
  PDBbind index dosyasını okuyup ham ve normalize label dosyalarını üretir.

- `ecfp_morgan_fingerprint.py`
  Ligand SDF dosyalarından ECFP (Morgan) fingerprint çıkarır.

- `ligand_to_graph_for_gnn.py`
  Ligand moleküllerini `torch_geometric.data.Data` formatında graph'a çevirir.

- `ligand_protein_to_graph_for_gat.py`
  Pocket PDB ve ligand SDF dosyalarından `HeteroData` tabanlı protein-ligand etkileşim graph'ı oluşturur.

- `final_data.py`
  Label, ECFP, GNN ve GAT çıktılarının kesişimini alarak final dataset dosyasını üretir.

- `parse_all.py`
  Eski eğitim hattı için ligand ve pocket dosyalarından `output_all/*.pkl` örnekleri üretir.

## Gereksinimler

Python 3.10 veya 3.11 önerilir.

Temel bağımlılıklar:

- `torch`
- `torch-geometric`
- `rdkit`
- `numpy`
- `scipy`
- `biopython`
- `tqdm`

Kurulum:

```bash
pip install -r requirements.txt
```

Notlar:

- `rdkit` bazı sistemlerde doğrudan `pip` ile sorunsuz kurulmayabilir. Gerekirse conda-forge üzerinden kurulum daha stabil olabilir.
- `torch-geometric` kurulumu, kullandığınız PyTorch ve CUDA/CPU sürümüne bağlı olabilir. Gerekirse önce PyTorch'u, sonra PyG'yi kendi resmi kurulum yönergelerine göre kurun.

## Beklenen Veri Yapısı

Betikler şu klasör yapısını varsayar:

```text
{your_file_path}/
├─ index/
│  └─ INDEX_refined_data.2020
├─ PDBbind_v2020_refined/
│  └─ refined-set/
│     ├─ 1abc/
│     │  ├─ 1abc_ligand.sdf
│     │  └─ 1abc_pocket.pdb
│     └─ ...
└─ processed_data/
```

Betiklerin içinde yer alan `'{your_file_path}'` alanlarını kendi dosya yolunuza göre güncellemeniz gerekir.

## Çalışma Sırası

### 1. Label dosyalarını üret

```bash
python data_normalization_and_save.py
```

Üretilen dosyalar:

- `processed_data/labels_raw.json`
- `processed_data/labels_normalized.json`
- `processed_data/label_stats.json`

### 2. ECFP fingerprint üret

```bash
python ecfp_morgan_fingerprint.py
```

Üretilen dosyalar:

- `processed_data/ecfp/ecfp_features.pt`
- `processed_data/ecfp/ecfp_failures.json`

### 3. Ligand graph'larını üret

```bash
python ligand_to_graph_for_gnn.py
```

Üretilen dosya:

- `processed_data/gnn/gnn_ligand_graphs.pt`

### 4. Protein-ligand etkileşim graph'larını üret

```bash
python ligand_protein_to_graph_for_gat.py
```

Üretilen dosya:

- `processed_data/gat/gat_interaction_graphs.pt`

### 5. Final dataset'i oluştur

```bash
python final_data.py
```

Üretilen dosya:

- `processed_data/final/pdbbind_refined_dataset.pt`

## Final Dataset Formatı

Final `.pt` dosyası, örneklerin listesi olarak kaydedilir. Her örnek yaklaşık olarak şu yapıya sahiptir:

```python
{
    "pdb": "1abc",
    "label": 6.92,
    "label_norm": 0.23,
    "ecfp": ...,
    "gnn_graph": ...,
    "gat_graph": ...
}
```

Burada:

- `label`: ham binding affinity değeri
- `label_norm`: normalize edilmiş hedef değer
- `ecfp`: fingerprint tensörü
- `gnn_graph`: ligand graph objesi
- `gat_graph`: protein-ligand heterojen graph objesi

## Önemli Notlar

- Betikler bağımsız görünse de bir veri işleme pipeline'ı olarak tasarlanmıştır; sıralı çalıştırılmaları gerekir.
- Bazı kompleksler parse/sanitize hatası, eksik dosya veya graph üretim problemi nedeniyle elenebilir.
- `final_data.py` sadece tüm branch'lerde başarılı olan kompleksleri final veri setine dahil eder.

## Geliştirme Önerisi

İsterseniz bir sonraki adımda bu betiklerdeki sabit path'leri kaldırıp:

- komut satırı argümanları (`argparse`)
- ortak config dosyası
- daha temiz hata loglama

ekleyerek depoyu tekrar düzenleyebilirim.
