from rdkit import Chem
from rdkit.Chem import AllChem, MACCSkeys
from rdkit.Chem.AtomPairs import Pairs, Sheridan
import numpy as np
import pickle

def load_bb_train_dicts(reverse=True):
    if reverse:
        with open('data/shrunken_data/train_dicts/BBs_dict_reverse_1.p', 'rb') as file:
            bbs_1 = pickle.load(file)

        with open('data/shrunken_data/train_dicts/BBs_dict_reverse_2.p', 'rb') as file:
            bbs_2 = pickle.load(file)

        with open('data/shrunken_data/train_dicts/BBs_dict_reverse_3.p', 'rb') as file:
            bbs_3 = pickle.load(file)
        return bbs_1, bbs_2, bbs_3
    else:
        with open('data/shrunken_data/train_dicts/BBs_dict_1.p', 'rb') as file:
            bbs_1 = pickle.load(file)

        with open('data/shrunken_data/train_dicts/BBs_dict_2.p', 'rb') as file:
            bbs_2 = pickle.load(file)

        with open('data/shrunken_data/train_dicts/BBs_dict_3.p', 'rb') as file:
            bbs_3 = pickle.load(file)
        return bbs_1, bbs_2, bbs_3

def load_bb_test_dicts(reverse=True):
    if reverse:
        with open('data/shrunken_data/test_dicts/BBs_dict_reverse_1_test.p', 'rb') as file:
            bbs_1 = pickle.load(file)

        with open('data/shrunken_data/test_dicts/BBs_dict_reverse_2_test.p', 'rb') as file:
            bbs_2 = pickle.load(file)

        with open('data/shrunken_data/test_dicts/BBs_dict_reverse_3_test.p', 'rb') as file:
            bbs_3 = pickle.load(file)
        return bbs_1, bbs_2, bbs_3
    else:
        with open('data/shrunken_data/test_dicts/BBs_dict_1_test.p', 'rb') as file:
            bbs_1 = pickle.load(file)

        with open('data/shrunken_data/test_dicts/BBs_dict_2_test.p', 'rb') as file:
            bbs_2 = pickle.load(file)

        with open('data/shrunken_data/test_dicts/BBs_dict_3_test.p', 'rb') as file:
            bbs_3 = pickle.load(file)
        return bbs_1, bbs_2, bbs_3
    
def load_bb_train_dicts_version(version, reverse=True):
    if reverse:
        with open(f'data/shrunken_data/version{version}_dicts/BBs_dict_reverse_1.p', 'rb') as file:
            bbs_1 = pickle.load(file)

        with open(f'data/shrunken_data/version{version}_dicts/BBs_dict_reverse_2.p', 'rb') as file:
            bbs_2 = pickle.load(file)

        with open(f'data/shrunken_data/version{version}_dicts/BBs_dict_reverse_3.p', 'rb') as file:
            bbs_3 = pickle.load(file)
        return bbs_1, bbs_2, bbs_3
    else:
        with open(f'data/shrunken_data/version{version}_dicts/BBs_dict_1.p', 'rb') as file:
            bbs_1 = pickle.load(file)

        with open(f'data/shrunken_data/version{version}_dicts/BBs_dict_2.p', 'rb') as file:
            bbs_2 = pickle.load(file)

        with open(f'data/shrunken_data/version{version}_dicts/BBs_dict_3.p', 'rb') as file:
            bbs_3 = pickle.load(file)
        return bbs_1, bbs_2, bbs_3

def load_bb_test_dicts_version(version, reverse=True):
    if reverse:
        with open(f'data/shrunken_data/version{version}_dicts/BBs_dict_reverse_1_test.p', 'rb') as file:
            bbs_1 = pickle.load(file)

        with open(f'data/shrunken_data/version{version}_dicts/BBs_dict_reverse_2_test.p', 'rb') as file:
            bbs_2 = pickle.load(file)

        with open(f'data/shrunken_data/version{version}_dicts/BBs_dict_reverse_3_test.p', 'rb') as file:
            bbs_3 = pickle.load(file)
        return bbs_1, bbs_2, bbs_3
    else:
        with open(f'data/shrunken_data/version{version}_dicts/BBs_dict_1_test.p', 'rb') as file:
            bbs_1 = pickle.load(file)

        with open(f'data/shrunken_data/version{version}_dicts/BBs_dict_2_test.p', 'rb') as file:
            bbs_2 = pickle.load(file)

        with open(f'data/shrunken_data/version{version}_dicts/BBs_dict_3_test.p', 'rb') as file:
            bbs_3 = pickle.load(file)
        return bbs_1, bbs_2, bbs_3
    
def retrieve_mol_fp(smiles, fingerprint_type, fingerprint_length=1024):
    """Generate and return the molecule's fingerprint as a numpy array.
        Args:
            smiles (str): SMILES string of molecule
            fingerprint_type (str): 'ECFP4', 'FCFP4', 'MACCS'
            fingerprint_length (int): length of bit array
        Returns:
            np.ndarray: The fingerprint as a NumPy array.
    """
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        raise ValueError(f"Invalid SMILES string: {smiles}.")
        
    if fingerprint_type == 'ECFP4':
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=fingerprint_length)
    elif fingerprint_type == 'FCFP4':
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, useFeatures=True, nBits=fingerprint_length)
    elif fingerprint_type == 'MACCS':
        fp = list(MACCSkeys.GenMACCSKeys(mol).ToBitString()[1:])
    elif fingerprint_type == 'APDP':
        ap_fp = Pairs.GetAtomPairFingerprint(mol)
        dp_fp = Sheridan.GetBPFingerprint(mol)
        fp = np.zeros(fingerprint_length, dtype=np.uint8)
        ap_nonzero_elements = ap_fp.GetNonzeroElements().keys()
        dp_nonzero_elements = dp_fp.GetNonzeroElements().keys()
        for i in ap_nonzero_elements:
            fp[i % fingerprint_length] = 1
        for i in dp_nonzero_elements:
            fp[(i + 8388608) % fingerprint_length] = 1
    else:
        raise ValueError("Unsupported fingerprint type. Choose 'ECFP4', 'FCFP4', 'MACCS', or 'APDP'.")
    
    return np.array(fp, dtype=np.uint8)

# Generate fingerprint dictionary based on a dictionary that has {0: 'SMILES0', 1: 'SMILES1', ...}
def generate_fp_dict(smiles_dict: dict, fingerprint_type: str, fingerprint_length=1024):
    fp_dict = {}
    for key, smiles in smiles_dict.items():
        fp_dict[key] = retrieve_mol_fp(smiles, fingerprint_type, fingerprint_length)
    return fp_dict
    
# Replace Dy group with PEG linker
def replace_Dy(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        return smiles
    dy_mol = Chem.MolFromSmiles('[Dy]')
    index = mol.GetSubstructMatch(dy_mol)
    if not index:
        print("DNA tag 'Dy' not found. Skipping.")
        return smiles
    
    peg_mol = Chem.MolFromSmiles('CCOCCOCCO')
    edited_mol = Chem.ReplaceSubstructs(mol, 
                                        dy_mol, 
                                        peg_mol)[0]
    
    return Chem.MolToSmiles(edited_mol)