"""
╔══════════════════════════════════════════════════════════════╗
║  ADIM 1 — LABEL'LARI OKU                                     ║
║                                                              ║
║  Amaç: Index dosyasından her kompleksin binding affinity     ║
║  değerini çek. Bu değer modelimizin TAHMİN ETMEYİ            ║
║  ÖĞRENECEĞI sayıdır.                                         ║
╚══════════════════════════════════════════════════════════════╝

Index dosyası formatı:
  # PDB  resolution  year  -logKd/Ki  Kd/Ki  ref  ligand
  1abc   2.10        2009   6.92      Kd=120nM ...

-logKd ne demek?
  Kd = 120 nM  →  -log10(120e-9) ≈ 6.92
  Değer büyükse ilaç proteine DAHA GÜÇLÜ bağlanıyor.
  Değer küçükse ilaç ZAYIF bağlanıyor.
"""

import os
import json


def parse_index_file(index_path):
    """
    PDBbind index dosyasını okur.

    Döner:
        {'1abc': 6.92, '2xyz': 8.14, ...}
    """
    labels = {}

    with open(index_path, 'r') as f:
        for line in f:
            # '#' ile başlayan satırlar açıklama, atla
            if line.startswith('#'):
                continue

            parts = line.strip().split()
            if len(parts) < 4:
                continue

            pdb_code = parts[0]          # örn: 1abc
            affinity = float(parts[3])   # örn: 6.92

            labels[pdb_code] = affinity

    vals = list(labels.values())
    print(f"  Toplam kompleks : {len(labels)}")
    print(f"  Min affinity    : {min(vals):.2f}")
    print(f"  Max affinity    : {max(vals):.2f}")
    print(f"  Ortalama        : {sum(vals)/len(vals):.2f}")
    return labels


def normalize_labels(labels):
    """
    Label'ları normalize et → mean=0, std=1

    NEDEN normalize ediyoruz?
      Model ham değer olan 6.92'yi öğrenmek yerine
      0 civarındaki küçük sayıları öğrenir.
      Bu eğitimi çok daha kararlı yapar.

      Geri çevirme formülü (model tahmin ettikten sonra):
        gercek_deger = tahmin * std + mean
    """
    vals = list(labels.values())
    mean = sum(vals) / len(vals)
    std  = (sum((v - mean)**2 for v in vals) / len(vals)) ** 0.5

    normalized = {k: (v - mean) / std for k, v in labels.items()}
    stats      = {'mean': mean, 'std': std}

    print(f"  Normalizasyon   : mean={mean:.4f}  std={std:.4f}")
    return normalized, stats


def save_labels(labels, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    normalized, stats = normalize_labels(labels)

    # 1) Ham değerler → model dışı analizler için
    with open(os.path.join(output_dir, 'labels_raw.json'), 'w') as f:
        json.dump(labels, f, indent=2)

    # 2) Normalize değerler → modele verilecek olan
    with open(os.path.join(output_dir, 'labels_normalized.json'), 'w') as f:
        json.dump(normalized, f, indent=2)

    # 3) İstatistikler → tahmin sonrası geri çevirmek için ŞART
    with open(os.path.join(output_dir, 'label_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"\n  Kaydedildi → {output_dir}/")
    print("    labels_raw.json        : ham affinity değerleri")
    print("    labels_normalized.json : modele verilecek değerler")
    print("    label_stats.json       : geri dönüşüm için mean & std")
    return normalized, stats

if __name__ == '__main__':
    INDEX_PATH = '{your_file_path}/index/INDEX_refined_data.2020'
    OUTPUT_DIR = '{your_file_path}/processed_data'

    print("=" * 55)
    print("ADIM 1: Label'lar okunuyor...")
    print("=" * 55)

    labels            = parse_index_file(INDEX_PATH)
    normalized, stats = save_labels(labels, OUTPUT_DIR)

    print("\nİlk 5 kompleks örneği:")
    for k, v in list(labels.items())[:5]:
        print(f"  {k} → ham: {v:.2f}   normalize: {normalized[k]:.4f}")
