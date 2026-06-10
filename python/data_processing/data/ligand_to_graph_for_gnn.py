"""
╔══════════════════════════════════════════════════════════════╗
║  ADIM 3 — GNN İÇİN LİGAND GRAPH'I                           ║
║                                                              ║
║  Hangi branch?  → GNN branch                                 ║
║  Girdi         : ligand .sdf dosyası                         ║
║  Çıktı         : PyG Data objesi (node + edge özellikleri)   ║
╚══════════════════════════════════════════════════════════════╝

ECFP'DEN FARKI NE?
  ECFP: "Bu molekülde hangi kimyasal gruplar VAR?" → sabit vektör
  GNN : Atomları NODE, bağları EDGE olarak modele verir.
        Model eğitim sırasında hangi özelliklerin önemli
        olduğunu KENDİ ÖĞRENIR.

GRAPH YAPISI:
  Node (düğüm) = her atom
    Özellikler: atom tipi, kaç bağı var, aromatik mi, vs.

  Edge (kenar) = iki atom arasındaki bağ
    Özellikler: bağ tipi (tek, çift, aromatik)

  Örnek: Su molekülü H-O-H
    Nodes: [H, O, H]
    Edges: [H→O, O→H, O→H, H→O]  (çift yönlü)
"""

import os
import json
import torch
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from torch_geometric.data import Data
from tqdm import tqdm


# ── Atom özellikleri ─────────────────────────────────────────
# Bunlar her atom için hesaplayacağımız sayılar.
# GNN bu sayılara bakarak atomu "anlar".

ATOM_TYPES = [6, 7, 8, 9, 15, 16, 17, 35, 53]
# Sırasıyla: C, N, O, F, P, S, Cl, Br, I
# (İlaç moleküllerinde en sık görülen elementler)


def atom_features(atom):
    """
    Bir RDKit atom objesinden özellik vektörü çıkarır.

    Döner: liste → [atom_tipi_onehot..., derece, aromatik, ring, yük, H_sayısı]
    Toplam boyut: 9 (one-hot) + 5 (sayısal) = 14
    """

    # 1) Atom tipi — one-hot encoding
    #    Örn: Karbon (6) → [1,0,0,0,0,0,0,0,0,0]
    #         Azot   (7) → [0,1,0,0,0,0,0,0,0,0]
    #         Bilinmeyen → [0,0,0,0,0,0,0,0,0,1]
    atom_type_oh = [0] * (len(ATOM_TYPES) + 1)
    atomic_num = atom.GetAtomicNum()
    if atomic_num in ATOM_TYPES:
        atom_type_oh[ATOM_TYPES.index(atomic_num)] = 1
    else:
        atom_type_oh[-1] = 1   # diğer elementler

    # 2) Sayısal özellikler
    degree    = atom.GetDegree()           # kaç komşusu var (0-6)
    aromatic  = int(atom.GetIsAromatic())  # benzen gibi halkada mı (0/1)
    in_ring   = int(atom.IsInRing())       # herhangi bir halkada mı (0/1)
    charge    = atom.GetFormalCharge()     # elektrik yükü (-2 ile +2 arası)
    num_hs    = atom.GetTotalNumHs()       # kaç H atomu bağlı (0-4)

    return atom_type_oh + [degree, aromatic, in_ring, charge, num_hs]
    # Toplam: 10 + 5 = 15 boyut


def bond_features(bond):
    """
    Bir RDKit bağ objesinden özellik vektörü çıkarır.

    Döner: [tek_bag, cift_bag, aromatik_bag, halka_bagi]
    """
    bt = bond.GetBondTypeAsDouble()
    return [
        int(bt == 1.0),   # tek bağ
        int(bt == 2.0),   # çift bağ
        int(bt == 1.5),   # aromatik bağ
        int(bond.IsInRing())  # halka bağı mı
    ]


def mol_to_graph(mol, pdb_code=''):
    """
    RDKit mol objesini PyG Data objesine çevirir.

    Döner:
        torch_geometric.data.Data objesi ya da None
    """
    if mol is None:
        return None

    # ── Node özellikleri ────────────────────────────────────
    node_feats = []
    for atom in mol.GetAtoms():
        node_feats.append(atom_features(atom))

    # Liste → tensor: shape (N_atom, 15)
    x = torch.tensor(node_feats, dtype=torch.float)

    # ── Gercek 3D koordinatlar ve atom metadata ─────────────
    conf = mol.GetConformer()
    pos = torch.tensor(
        [list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())],
        dtype=torch.float,
    )
    atom_symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    atom_numbers = torch.tensor([atom.GetAtomicNum() for atom in mol.GetAtoms()], dtype=torch.long)
    rdkit_atom_indices = torch.arange(mol.GetNumAtoms(), dtype=torch.long)

    # ── Edge özellikleri ────────────────────────────────────
    # Graf çift yönlü olmalı: A→B ve B→A ayrı ayrı eklenir
    edge_index = []   # hangi node hangi node'a bağlı
    edge_attr  = []   # bağın özellikleri

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        feat = bond_features(bond)

        # İki yön
        edge_index.append([i, j])
        edge_index.append([j, i])
        edge_attr.append(feat)
        edge_attr.append(feat)

    if len(edge_index) == 0:
        return None  # bağ yoksa geçersiz molekül

    # Liste → tensor
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    # .t() → shape (2, N_edge) — PyG bu formatı bekler
    # contiguous() → bellek düzenini optimize eder

    edge_attr = torch.tensor(edge_attr, dtype=torch.float)
    # shape (N_edge, 4)

    return Data(
        x          = x,           # (N_atom, 15)  node özellikleri
        pos        = pos,         # (N_atom, 3)   gercek ligand koordinatlari
        edge_index = edge_index,  # (2, N_edge)   hangi atomlar bağlı
        edge_attr  = edge_attr,   # (N_edge, 4)   bağ özellikleri
        atom_symbols= atom_symbols,
        atom_numbers= atom_numbers,
        rdkit_atom_indices= rdkit_atom_indices,
    )


def generate_gnn_graphs(data_dir, labels, output_dir):
    """
    Tüm kompleksler için GNN ligand graph'ı üretir.
    """
    os.makedirs(output_dir, exist_ok=True)

    results  = {}
    failures = []

    print(f"  {len(labels)} kompleks için ligand graph üretiliyor...\n")

    for pdb in tqdm(labels.keys(), desc="GNN Graph"):
        sdf_path = os.path.join(data_dir, pdb, f'{pdb}_ligand.sdf')

        if not os.path.exists(sdf_path):
            failures.append((pdb, 'dosya yok'))
            continue

        # SDF oku ve H atomlarını kaldır (daha temiz graph)
        supplier = Chem.SDMolSupplier(sdf_path, removeHs=True)
        mol = supplier[0] if supplier else None

        if mol is None:
            failures.append((pdb, 'parse hatası'))
            continue

        try:
            Chem.SanitizeMol(mol)
        except:
            failures.append((pdb, 'sanitize hatası'))
            continue

        graph = mol_to_graph(mol, pdb)

        if graph is None:
            failures.append((pdb, 'graph hatası'))
            continue

        results[pdb] = graph

    # Kaydet
    save_path = os.path.join(output_dir, 'gnn_ligand_graphs.pt')
    torch.save(results, save_path)

    print(f"\n  Başarılı  : {len(results)}")
    print(f"  Başarısız : {len(failures)}")
    print(f"  Kaydedildi: {save_path}")

    # Örnek göster
    print("\n  Örnek graph:")
    for pdb, g in list(results.items())[:2]:
        print(f"    {pdb}:")
        print(f"      Node sayısı (atom)  : {g.x.shape[0]}")
        print(f"      Node özellik boyutu : {g.x.shape[1]}  (15 özellik/atom)")
        print(f"      Edge sayısı (bağ×2) : {g.edge_index.shape[1]}")

    return results, failures


if __name__ == '__main__':
    DATA_DIR   = '{your_file_path}/PDBbind_v2020_refined/refined-set'
    OUTPUT_DIR = '{your_file_path}/processed_data/gnn'

    with open('{your_file_path}/processed_data/labels_raw.json') as f:
        labels = json.load(f)

    print("=" * 55)
    print("ADIM 3: GNN ligand graph'ları üretiliyor...")
    print("=" * 55)

    results, failures = generate_gnn_graphs(DATA_DIR, labels, OUTPUT_DIR)

    print("\nGNN graph üretimi tamamlandı.")
    print("Sonraki adım → GAT için protein+ligand graph'ı (step4)")