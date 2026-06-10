"""
╔══════════════════════════════════════════════════════════════╗
║  ADIM 5 — HERŞEYİ BİRLEŞTİR & SON VERİSETİ OLUŞTUR         ║
║                                                              ║
║  Bu adım tüm branch çıktılarını ve label'ları                ║
║  tek bir yerde toplar.                                       ║
║  Model ekibi bu dosyayı alır ve direkt kullanır.             ║
╚══════════════════════════════════════════════════════════════╝

BU ADIMDA NE YAPIYORUZ?
  Önceki adımlarda ürettiğimiz her şeyi doğruluyoruz:
    ✓ ECFP vektörü var mı?
    ✓ GNN graph'ı var mı?
    ✓ GAT graph'ı var mı?
    ✓ Label var mı?

  Hepsi tam olan kompleksleri tek bir listeye koyuyoruz.
  Eksik olanları atlıyoruz (log'a yazıyoruz).

SON DATASET YAPISI:
  Her eleman bir sözlük:
  {
    'pdb'      : '1abc',
    'label'    : 6.92,              ← ham affinity
    'label_norm': 0.23,             ← normalize affinity
    'ecfp'     : tensor(2048,),     ← ECFP branch girdi
    'gnn_graph': Data(...),         ← GNN branch girdi
    'gat_graph': HeteroData(...),   ← GAT branch girdi
  }

YSA KATMANINDA NE OLACAK? (model tarafı)
  GAT  → global pooling → 128 boyut ─┐
  GNN  → global pooling →  64 boyut  ├→ concat → 2240 boyut → MLP → 1 sayı
  ECFP →                2048 boyut ─┘
"""

import os
import json
import torch
from tqdm import tqdm


def build_final_dataset(
    labels_raw_path,
    labels_norm_path,
    ecfp_path,
    gnn_path,
    gat_path,
    output_dir
):
    """
    Tüm branch çıktılarını birleştirir ve final dataset oluşturur.
    """
    os.makedirs(output_dir, exist_ok=True)

    # ── Dosyaları yükle ──────────────────────────────────────
    print("  Dosyalar yükleniyor...")

    with open(labels_raw_path) as f:
        labels_raw = json.load(f)

    with open(labels_norm_path) as f:
        labels_norm = json.load(f)

    print("  ECFP vektörleri yükleniyor...")
    ecfp_dict = torch.load(ecfp_path, weights_only=False)

    print("  GNN graph'ları yükleniyor...")
    gnn_dict = torch.load(gnn_path, weights_only=False)

    print("  GAT graph'ları yükleniyor...")
    gat_dict = torch.load(gat_path, weights_only=False)

    print(f"\n  Label sayısı : {len(labels_raw)}")
    print(f"  ECFP sayısı  : {len(ecfp_dict)}")
    print(f"  GNN sayısı   : {len(gnn_dict)}")
    print(f"  GAT sayısı   : {len(gat_dict)}")

    # ── Kesişim: hepsinde olan kompleksler ───────────────────
    # Bir branch'te eksik olan kompleksi kullanamazsın
    valid_pdbs = (
        set(labels_raw.keys()) &
        set(ecfp_dict.keys()) &
        set(gnn_dict.keys()) &
        set(gat_dict.keys())
    )

    all_pdbs    = set(labels_raw.keys())
    missing_any = all_pdbs - valid_pdbs

    print(f"\n  Tüm branch'lerde tam olan : {len(valid_pdbs)}")
    print(f"  En az bir branch'te eksik : {len(missing_any)}")

    if missing_any:
        missing_path = os.path.join(output_dir, 'missing_complexes.json')
        with open(missing_path, 'w') as f:
            json.dump(list(missing_any), f, indent=2)
        print(f"  Eksikler kaydedildi       : {missing_path}")

    # ── Final dataset listesi ─────────────────────────────────
    dataset = []

    for pdb in tqdm(sorted(valid_pdbs), desc="Birleştiriliyor"):
        sample = {
            'pdb'       : pdb,
            'label'     : labels_raw[pdb],       # ham affinity (6.92 gibi)
            'label_norm': labels_norm[pdb],       # normalize affinity
            'ecfp'      : ecfp_dict[pdb],         # tensor (2048,)
            'gnn_graph' : gnn_dict[pdb],          # PyG Data
            'gat_graph' : gat_dict[pdb],          # PyG HeteroData
        }
        dataset.append(sample)

    # ── Kaydet ───────────────────────────────────────────────
    save_path = os.path.join(output_dir, 'pdbbind_refined_dataset.pt')
    torch.save(dataset, save_path)

    # ── Özet rapor ───────────────────────────────────────────
    print(f"\n{'='*55}")
    print("  FİNAL VERİSETİ ÖZET")
    print(f"{'='*55}")
    print(f"  Toplam kompleks    : {len(dataset)}")
    print(f"  Kaydedildi         : {save_path}")

    # Boyut bilgisi
    if dataset:
        s = dataset[0]
        print(f"\n  Her örnek için:")
        print(f"    ECFP vektörü         : {list(s['ecfp'].shape)}")
        print(f"    GNN node özelliği    : {list(s['gnn_graph'].x.shape)}")
        if hasattr(s['gnn_graph'], 'pos'):
            print(f"    GNN ligand pos       : {list(s['gnn_graph'].pos.shape)}")
        print(f"    GNN edge sayısı      : {s['gnn_graph'].edge_index.shape[1]}")
        print(f"    GAT ligand node      : {list(s['gat_graph']['ligand'].x.shape)}")
        if 'pos' in s['gat_graph']['ligand']:
            print(f"    GAT ligand pos       : {list(s['gat_graph']['ligand'].pos.shape)}")
        print(f"    GAT protein node     : {list(s['gat_graph']['protein'].x.shape)}")
        if 'pos' in s['gat_graph']['protein']:
            print(f"    GAT protein pos      : {list(s['gat_graph']['protein'].pos.shape)}")
        n_cross = s['gat_graph']['ligand','interact','protein'].edge_index.shape[1]
        print(f"    GAT çapraz edge      : {n_cross}")
        print(f"    Label (ham)          : {s['label']:.2f}")
        print(f"    Label (normalize)    : {s['label_norm']:.4f}")

    print(f"\n  Model ekibi şunu yapacak:")
    print(f"    dataset = torch.load('{save_path}')")
    print(f"    sample  = dataset[0]")
    print(f"    ecfp    = sample['ecfp']       # ECFP branch'e ver")
    print(f"    gnn_g   = sample['gnn_graph']  # GNN branch'e ver")
    print(f"    gat_g   = sample['gat_graph']  # GAT branch'e ver")
    print(f"    label   = sample['label_norm'] # YSA çıktısıyla karşılaştır")

    return dataset


if __name__ == '__main__':
    OUTPUT_DIR = '{your_file_path}/processed_data/final'

    print("=" * 55)
    print("ADIM 5: Final dataset birleştiriliyor...")
    print("=" * 55)

    dataset = build_final_dataset(
        labels_raw_path  = '{your_file_path}/processed_data/labels_raw.json',
        labels_norm_path = '{your_file_path}/processed_data/labels_normalized.json',
        ecfp_path        = '{your_file_path}/processed_data/ecfp/ecfp_features.pt',
        gnn_path         = '{your_file_path}/processed_data/gnn/gnn_ligand_graphs.pt',
        gat_path         = '{your_file_path}/processed_data/gat/gat_interaction_graphs.pt',
        output_dir       = OUTPUT_DIR
    )

    print("\nTüm adımlar tamamlandı!")
    print("Teslim edilecek dosya: processed_data/final/pdbbind_refined_dataset.pt")