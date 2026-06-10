"""
╔══════════════════════════════════════════════════════════════╗
║  ADIM 4 — GAT İÇİN PROTEİN + LİGAND ETKİLEŞİM GRAPH'I      ║
║                                                              ║
║  Hangi branch?  → GAT branch                                 ║
║  Girdi         : pocket .pdb  +  ligand .sdf                 ║
║  Çıktı         : HeteroData (iki tip node, üç tip edge)      ║
╚══════════════════════════════════════════════════════════════╝

GNN'DEN FARKI NE?
  GNN'de sadece ligand vardı.
  GAT'ta hem protein (pocket) hem ligand var ve
  aralarındaki ETKİLEŞİM edge'leri kurulur.

  GAT'ın "attention" mekanizması şunu sorar:
    "Bu protein amino asidi ile bu ligand atomu
     arasındaki bağ ne kadar ÖNEMLİ?"
  Bunu eğitim sırasında kendisi öğrenir.

GRAPH YAPISI:
  ┌─────────────────────────────────────────┐
  │  LİGAND NODE'LARI   │  PROTEİN NODE'LARI │
  │  (atomlar)          │  (amino asitler)    │
  │                     │                     │
  │  ←── ligand iç bağlar ───►               │
  │                     │  ←── protein iç ──► │
  │  ←────── çapraz etkileşim (5Å) ──────►   │
  └─────────────────────────────────────────┘

MESAFE EŞİĞİ:
  5 Å (Angstrom) altındaki protein-ligand atom çiftlerine
  edge konur. Bu biyokimyasal olarak "temas mesafesi"dir.
"""

import os
import json
import torch
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from Bio.PDB import PDBParser
from scipy.spatial import distance_matrix as scipy_dist_matrix
from torch_geometric.data import HeteroData
from tqdm import tqdm


# ── Sabitler ─────────────────────────────────────────────────
INTERACTION_CUTOFF = 5.0   # Angstrom — etkileşim mesafesi
PROTEIN_CUTOFF     = 8.0   # Angstrom — protein iç edge mesafesi

# 20 standart amino asit (one-hot için)
AA_TYPES = [
    'ALA','ARG','ASN','ASP','CYS',
    'GLN','GLU','GLY','HIS','ILE',
    'LEU','LYS','MET','PHE','PRO',
    'SER','THR','TRP','TYR','VAL'
]

ATOM_TYPES = [6, 7, 8, 9, 15, 16, 17, 35, 53]


# ── Özellik fonksiyonları ─────────────────────────────────────

def atom_features_gat(atom):
    """Ligand atomu için 15 boyutlu özellik vektörü (ADIM 3 ile aynı)."""
    atom_type_oh = [0] * (len(ATOM_TYPES) + 1)
    atomic_num = atom.GetAtomicNum()
    if atomic_num in ATOM_TYPES:
        atom_type_oh[ATOM_TYPES.index(atomic_num)] = 1
    else:
        atom_type_oh[-1] = 1

    return atom_type_oh + [
        atom.GetDegree(),
        int(atom.GetIsAromatic()),
        int(atom.IsInRing()),
        atom.GetFormalCharge(),
        atom.GetTotalNumHs()
    ]


def residue_features(residue):
    """
    Protein amino asiti için özellik vektörü.

    One-hot amino asit tipi (21 boyut: 20 standart + 1 bilinmeyen)
    Boyut: 21
    """
    resname = residue.get_resname().strip()
    oh = [0] * (len(AA_TYPES) + 1)
    if resname in AA_TYPES:
        oh[AA_TYPES.index(resname)] = 1
    else:
        oh[-1] = 1   # standart dışı amino asit
    return oh


def residue_metadata(residue):
    """Protein residue dugumunu PDB ile tekrar eslemek icin metadata dondurur."""
    residue_id = residue.get_id()
    return {
        'resname': residue.get_resname().strip(),
        'chain_id': residue.get_parent().id,
        'resseq': int(residue_id[1]),
        'icode': residue_id[2].strip() if isinstance(residue_id[2], str) else str(residue_id[2]).strip(),
    }


def get_residue_coords(residue):
    """
    Amino asitin merkez koordinatını döner (CA atomu = alfa karbon).
    CA yoksa ilk atomun koordinatını kullanır.
    """
    try:
        return list(residue['CA'].get_vector())
    except KeyError:
        atoms = list(residue.get_atoms())
        if atoms:
            return list(atoms[0].get_vector())
        return None


# ── Ana graph oluşturma fonksiyonu ───────────────────────────

def build_gat_graph(pocket_pdb_path, ligand_sdf_path):
    """
    Pocket PDB + Ligand SDF → HeteroData graph

    HeteroData nedir?
      İki farklı tip node var: 'ligand' ve 'protein'
      Üç tip edge var:
        ('ligand', 'bond', 'ligand')         → ligand iç bağlar
        ('protein', 'contact', 'protein')    → yakın amino asitler
        ('ligand', 'interact', 'protein')    → çapraz etkileşim
    """

    # ════════════════════════════════
    # 1) LİGAND TARAFINI İŞLE
    # ════════════════════════════════
    supplier = Chem.SDMolSupplier(ligand_sdf_path, removeHs=True)
    mol = supplier[0] if supplier else None

    if mol is None:
        return None

    try:
        Chem.SanitizeMol(mol)
    except:
        return None

    # Ligand atom koordinatları (3D pozisyonlar)
    conf = mol.GetConformer()
    lig_coords = np.array([list(conf.GetAtomPosition(i))
                           for i in range(mol.GetNumAtoms())])
    # shape: (N_lig_atom, 3)

    # Ligand node özellikleri
    lig_feats = [atom_features_gat(a) for a in mol.GetAtoms()]
    lig_x = torch.tensor(lig_feats, dtype=torch.float)
    # shape: (N_lig_atom, 15)
    lig_pos = torch.tensor(lig_coords, dtype=torch.float)
    lig_atom_symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    lig_atom_numbers = torch.tensor([atom.GetAtomicNum() for atom in mol.GetAtoms()], dtype=torch.long)
    lig_atom_indices = torch.arange(mol.GetNumAtoms(), dtype=torch.long)

    # Ligand iç edge'leri (bağlar)
    lig_ei = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        lig_ei += [[i, j], [j, i]]

    if len(lig_ei) == 0:
        return None

    lig_edge_index = torch.tensor(lig_ei, dtype=torch.long).t().contiguous()


    # ════════════════════════════════
    # 2) PROTEİN TARAFINI İŞLE
    # ════════════════════════════════
    biopython_parser = PDBParser(QUIET=True)

    try:
        structure = biopython_parser.get_structure('pocket', pocket_pdb_path)
    except:
        return None

    prot_feats  = []
    prot_coords = []
    prot_meta   = []

    for model in structure:
        for chain in model:
            for residue in chain:
                # Sadece standart amino asitler (HETATM hariç)
                if residue.get_id()[0] != ' ':
                    continue

                coords = get_residue_coords(residue)
                if coords is None:
                    continue

                prot_feats.append(residue_features(residue))
                prot_coords.append(coords)
                prot_meta.append(residue_metadata(residue))

    if len(prot_feats) < 2:
        return None

    prot_coords = np.array(prot_coords)   # (N_res, 3)
    prot_x = torch.tensor(prot_feats, dtype=torch.float)
    prot_pos = torch.tensor(prot_coords, dtype=torch.float)
    prot_resnames = [meta['resname'] for meta in prot_meta]
    prot_chain_ids = [meta['chain_id'] for meta in prot_meta]
    prot_resseq = torch.tensor([meta['resseq'] for meta in prot_meta], dtype=torch.long)
    prot_icodes = [meta['icode'] for meta in prot_meta]
    # shape: (N_res, 21)

    # Protein iç edge'leri: 8Å'dan yakın amino asitler
    prot_dist = scipy_dist_matrix(prot_coords, prot_coords)
    pi, pj = np.where((prot_dist < PROTEIN_CUTOFF) & (prot_dist > 0))
    prot_edge_index = torch.tensor(
        np.vstack([pi, pj]), dtype=torch.long
    )


    # ════════════════════════════════
    # 3) ÇAPRAZ ETKİLEŞİM EDGE'LERİ
    # ════════════════════════════════
    # Ligand atomu ↔ Protein amino asiti arası mesafe hesapla
    cross_dist = scipy_dist_matrix(lig_coords, prot_coords)
    # shape: (N_lig_atom, N_res)

    # 5Å altındaki çiftlere edge koy
    li, pi = np.where(cross_dist < INTERACTION_CUTOFF)
    # li: ligand atom indeksleri
    # pi: protein residue indeksleri

    if len(li) == 0:
        # Etkileşim yoksa bu kompleks geçersiz
        return None

    cross_edge_index_lig2prot = torch.tensor(
        np.vstack([li, pi]), dtype=torch.long
    )
    cross_edge_index_prot2lig = torch.tensor(
        np.vstack([pi, li]), dtype=torch.long
    )

    # Kenar özelliği olarak mesafeyi de ekle
    cross_dist_vals = cross_dist[li, pi]
    cross_edge_attr = torch.tensor(
        cross_dist_vals.reshape(-1, 1), dtype=torch.float
    )
    # shape: (N_cross_edge, 1)


    # ════════════════════════════════
    # 4) HeteroData OBJESİNE TOPLA
    # ════════════════════════════════
    data = HeteroData()

    # Node özellikleri
    data['ligand'].x  = lig_x    # (N_lig, 15)
    data['ligand'].pos = lig_pos
    data['ligand'].atom_symbols = lig_atom_symbols
    data['ligand'].atom_numbers = lig_atom_numbers
    data['ligand'].rdkit_atom_indices = lig_atom_indices
    data['protein'].x = prot_x   # (N_prot, 21)
    data['protein'].pos = prot_pos
    data['protein'].residue_names = prot_resnames
    data['protein'].chain_ids = prot_chain_ids
    data['protein'].residue_ids = prot_resseq
    data['protein'].insertion_codes = prot_icodes

    # Ligand iç bağlar
    data['ligand', 'bond', 'ligand'].edge_index = lig_edge_index

    # Protein iç bağlar (yakın amino asitler)
    data['protein', 'contact', 'protein'].edge_index = prot_edge_index

    # Protein-Ligand çapraz etkileşim
    data['ligand', 'interact', 'protein'].edge_index = cross_edge_index_lig2prot
    data['ligand', 'interact', 'protein'].edge_attr  = cross_edge_attr

    data['protein', 'interact', 'ligand'].edge_index = cross_edge_index_prot2lig
    data['protein', 'interact', 'ligand'].edge_attr  = cross_edge_attr

    return data


def generate_gat_graphs(data_dir, labels, output_dir):
    """Tüm kompleksler için GAT graph üretir."""
    os.makedirs(output_dir, exist_ok=True)

    results  = {}
    failures = []

    print(f"  {len(labels)} kompleks için GAT graph üretiliyor...")
    print(f"  Etkileşim kesimi: {INTERACTION_CUTOFF} Å\n")

    for pdb in tqdm(labels.keys(), desc="GAT Graph"):
        pocket_path = os.path.join(data_dir, pdb, f'{pdb}_pocket.pdb')
        ligand_path = os.path.join(data_dir, pdb, f'{pdb}_ligand.sdf')

        if not os.path.exists(pocket_path):
            failures.append((pdb, 'pocket yok'))
            continue
        if not os.path.exists(ligand_path):
            failures.append((pdb, 'ligand yok'))
            continue

        graph = build_gat_graph(pocket_path, ligand_path)

        if graph is None:
            failures.append((pdb, 'graph hatası'))
            continue

        results[pdb] = graph

    save_path = os.path.join(output_dir, 'gat_interaction_graphs.pt')
    torch.save(results, save_path)

    print(f"\n  Başarılı  : {len(results)}")
    print(f"  Başarısız : {len(failures)}")
    print(f"  Kaydedildi: {save_path}")

    print("\n  Örnek graph:")
    for pdb, g in list(results.items())[:2]:
        n_lig  = g['ligand'].x.shape[0]
        n_prot = g['protein'].x.shape[0]
        n_cross = g['ligand', 'interact', 'protein'].edge_index.shape[1]
        print(f"    {pdb}:")
        print(f"      Ligand atom sayısı   : {n_lig}")
        print(f"      Protein residue sayısı: {n_prot}")
        print(f"      Çapraz etkileşim sayısı: {n_cross}")

    return results, failures


if __name__ == '__main__':
    DATA_DIR   = '{your_file_path}/PDBbind_v2020_refined/refined-set'
    OUTPUT_DIR = '{your_file_path}/processed_data/gat'

    with open('{your_file_path}/processed_data/labels_raw.json') as f:
        labels = json.load(f)

    print("=" * 55)
    print("ADIM 4: GAT etkileşim graph'ları üretiliyor...")
    print("=" * 55)

    results, failures = generate_gat_graphs(DATA_DIR, labels, OUTPUT_DIR)

    print("\nGAT graph üretimi tamamlandı.")
    print("Sonraki adım → Hepsini birleştir (step5)")