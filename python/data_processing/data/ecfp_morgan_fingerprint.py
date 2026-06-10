import os
import json
import torch
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from tqdm import tqdm

# Global Jeneratör (Modern RDKit yapısı)
mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def ligand_to_ecfp(sdf_path, n_bits=2048):
    """
    Kademeli kurtarma mekanizmalı ECFP dönüştürücü.
    """
    # 1. Okuma aşaması
    suppl = Chem.SDMolSupplier(sdf_path, removeHs=False)
    mol = suppl[0]
    if mol is None: return None
    
    # 2. 3D koordinatlarını atıp sadece topolojiye odaklan
    mol.RemoveAllConformers()
    
    # 3. Yeniden İnşa (En güçlü temizleme yöntemi)
    # Molekülü SMILES üzerinden tekrar oluşturmak tüm bozuk bağ bilgilerini sıfırlar
    try:
        mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
    except:
        pass # Başarısızsa orijinal mol ile devam et
        
    if mol is None: return None

    # 4. Kademeli Sanitizasyon
    # A) Tam Sanitizasyon
    try:
        Chem.SanitizeMol(mol)
    except:
        try:
            # B) Aromatiklik kurallarını esnet (Kekulize etme)
            Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE)
        except:
            # C) Hiçbirini yapamıyorsak, en azından ham haliyle fingerprint dene
            try:
                pass 
            except:
                return None

    # 5. Fingerprint üret
    try:
        fp = mfpgen.GetFingerprint(mol)
        arr = np.zeros((n_bits,), dtype=np.float32)
        Chem.DataStructs.ConvertToNumpyArray(fp, arr)
        return torch.tensor(arr, dtype=torch.float32)
    except:
        return None

def generate_all_ecfp(data_dir, labels, output_dir, n_bits=2048):
    os.makedirs(output_dir, exist_ok=True)
    results = {}
    failures = []
    pdb_codes = list(labels.keys())

    print(f"\nİşlem başlıyor: {len(pdb_codes)} kompleks işlenecek.")
    
    for pdb in tqdm(pdb_codes, desc="ECFP"):
        sdf_path = os.path.join(data_dir, pdb, f'{pdb}_ligand.sdf')

        if not os.path.exists(sdf_path):
            failures.append((pdb, 'dosya bulunamadı'))
            continue

        fp = ligand_to_ecfp(sdf_path, n_bits=n_bits)

        if fp is None:
            failures.append((pdb, 'işlenemedi'))
            continue

        results[pdb] = fp

    # Kaydetme
    save_path = os.path.join(output_dir, 'ecfp_features.pt')
    torch.save(results, save_path)

    print(f"\n--- İŞLEM ÖZETİ ---")
    print(f"Başarılı : {len(results)}")
    print(f"Hatalı   : {len(failures)}")
    print(f"Kaydedilen dosya: {save_path}\n")
    return results, failures

if __name__ == '__main__':
    # Konfigürasyon
    DATA_DIR   = '{your_file_path}/PDBbind_v2020_refined/refined-set'
    OUTPUT_DIR = '{your_file_path}/processed_data/ecfp'
    LABEL_PATH = '{your_file_path}/processed_data/labels_raw.json'

    with open(LABEL_PATH) as f:
        labels = json.load(f)

    results, failures = generate_all_ecfp(DATA_DIR, labels, OUTPUT_DIR)


# Hatalı Çıktıları Kaydetme
import torch, json

ecfp = torch.load(os.path.join(OUTPUT_DIR, 'ecfp_features.pt'))
labels = json.load(open(LABEL_PATH))

basarili_ids = set(ecfp.keys())
tum_ids = set(labels.keys())
failed_ids = list(tum_ids - basarili_ids)

with open(os.path.join(OUTPUT_DIR, 'ecfp_failures.json'), 'w') as f:
    json.dump(failed_ids, f, indent=2)

print(f"Başarılı: {len(basarili_ids)}")
print(f"Hatalı  : {len(failed_ids)}")
print("Kaydedildi: ecfp_failures.json")