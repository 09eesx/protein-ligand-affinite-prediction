import os
import pickle
import shutil
import tempfile
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser
from rdkit import Chem


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROOT_PATH = PROJECT_ROOT / 'P-L(1)' / '2011-2019'
OUTPUT_PATH = PROJECT_ROOT / 'output_all'


def read_ligand(complex_id, ligand_sdf_path, ligand_mol2_path, temp_dir):
    mol = None
    staged_sdf_path = temp_dir / f'{complex_id}_ligand.sdf'
    staged_mol2_path = temp_dir / f'{complex_id}_ligand.mol2'

    if ligand_sdf_path.exists():
        shutil.copy2(ligand_sdf_path, staged_sdf_path)
        supplier = Chem.SDMolSupplier(str(staged_sdf_path), sanitize=False, removeHs=False)
        if len(supplier) > 0:
            mol = supplier[0]
        del supplier

    if mol is None and ligand_mol2_path.exists():
        shutil.copy2(ligand_mol2_path, staged_mol2_path)
        mol = Chem.MolFromMol2File(str(staged_mol2_path), sanitize=False)

    if mol is None:
        raise ValueError(f'Ligand okunamadi: {complex_id}')

    return mol


def ligand_features(mol):
    node_features = []
    for atom in mol.GetAtoms():
        node_features.append([
            atom.GetAtomicNum(),
            atom.GetFormalCharge(),
            int(atom.GetHybridization()),
            int(atom.GetIsAromatic()),
            atom.GetDegree(),
            atom.GetTotalNumHs(),
        ])

    edge_index = []
    edge_attr = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        # Undirected graph expectation in many GNN setups.
        edge_index.append([i, j])
        edge_index.append([j, i])

        bond_feat = [bond.GetBondTypeAsDouble(), int(bond.GetIsConjugated()), int(bond.IsInRing())]
        edge_attr.append(bond_feat)
        edge_attr.append(bond_feat)

    conf = mol.GetConformer()
    coords = []
    for i in range(mol.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        coords.append([pos.x, pos.y, pos.z])

    return np.array(node_features), np.array(edge_index), np.array(edge_attr), np.array(coords)


def pocket_features(complex_id, pocket_path, temp_dir, parser):
    staged_pocket_path = temp_dir / f'{complex_id}_pocket.pdb'
    shutil.copy2(pocket_path, staged_pocket_path)
    structure = parser.get_structure(complex_id, str(staged_pocket_path))

    pocket_coords = []
    pocket_node_features = []

    for atom in structure.get_atoms():
        pocket_coords.append(atom.coord)
        element = atom.element.strip() or atom.get_name()[0]
        pocket_node_features.append([ord(element[0])])

    return np.array(pocket_node_features), np.array(pocket_coords)


def main():
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    parser = PDBParser(QUIET=True)

    success = 0
    failed = 0

    for folder in ROOT_PATH.iterdir():
        if not folder.is_dir():
            continue

        complex_id = folder.name
        ligand_mol2_path = folder / f'{complex_id}_ligand.mol2'
        ligand_sdf_path = folder / f'{complex_id}_ligand.sdf'
        pocket_path = folder / f'{complex_id}_pocket.pdb'

        try:
            with tempfile.TemporaryDirectory(prefix='binding_affinity_') as temp_dir_str:
                temp_dir = Path(temp_dir_str)

                mol = read_ligand(complex_id, ligand_sdf_path, ligand_mol2_path, temp_dir)
                node_features, edge_index, edge_attr, coords = ligand_features(mol)
                pocket_node_features, pocket_coords = pocket_features(
                    complex_id, pocket_path, temp_dir, parser
                )

                sample = {
                    'complex_id': complex_id,
                    'ligand_node_features': node_features,
                    'ligand_edge_index': edge_index,
                    'ligand_edge_attr': edge_attr,
                    'ligand_coords': coords,
                    'pocket_node_features': pocket_node_features,
                    'pocket_coords': pocket_coords,
                    'affinity': None,
                }

                with open(OUTPUT_PATH / f'{complex_id}.pkl', 'wb') as f:
                    pickle.dump(sample, f)

            success += 1
            print(f'[OK] {complex_id}')

        except Exception as exc:
            failed += 1
            print(f'[HATA] {complex_id}: {exc}')

    print('\nBITTI')
    print('Basarili:', success)
    print('Hatali:', failed)


if __name__ == '__main__':
    main()
