import torch
from torch.utils.data import Dataset
from rdkit import Chem
import numpy as np

from utils import retrieve_mol_fp

# A dataset that is built using array of BB indices (e.g., [[0, 0, 1], [0, 0, 24], etc) and 3 dictionary of building blocks FPs
class TrainBBFPDataset_v1(Dataset):
    def __init__(self, indices, bbs_1_fps, bbs_2_fps, bbs_3_fps, labels):
        self.indices = indices
        self.bbs_1_fps = bbs_1_fps
        self.bbs_2_fps = bbs_2_fps
        self.bbs_3_fps = bbs_3_fps
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        index = self.indices[idx]
        
        # Fetch the fingerprints for each building block type
        fp1 = torch.tensor(self.bbs_1_fps[index[0]], dtype=torch.float32)
        fp2 = torch.tensor(self.bbs_2_fps[index[1]], dtype=torch.float32)
        fp3 = torch.tensor(self.bbs_3_fps[index[2]], dtype=torch.float32)

        # Concatenate the fingerprints
        concatenated_fp = torch.cat((fp1, fp2, fp3), dim=0)
        
        return concatenated_fp, torch.tensor(self.labels[idx], dtype=torch.float32)
    
# A dataset that is built using array of BB indices (e.g., [[0, 0, 1], [0, 0, 24], etc) and 3 dictionary of building blocks FPs
# Unlike version 1, this version uses the fact that BB2 and BB3 can switch places to take the union of the two fingerprints
# before concatenating them to BB1
class TrainBBFPDataset_v2(Dataset):
    def __init__(self, indices, bbs_1_fps, bbs_2_fps, bbs_3_fps, labels):
        self.indices = indices
        self.bbs_1_fps = bbs_1_fps
        self.bbs_2_fps = bbs_2_fps
        self.bbs_3_fps = bbs_3_fps
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        index = self.indices[idx]
        
        # Fetch the fingerprints for each building block type
        # Perform union of BB2 and BB3
        fp1 = torch.tensor(self.bbs_1_fps[index[0]], dtype=torch.float32)
        fp_comb = torch.tensor(np.bitwise_or(self.bbs_2_fps[index[1]], self.bbs_3_fps[index[2]]), dtype=torch.float32)

        # Concatenate the fingerprints
        concatenated_fp = torch.cat((fp1, fp_comb), dim=0)
        
        return concatenated_fp, torch.tensor(self.labels[idx], dtype=torch.float32)
    
# A dataset that is built from a list of fingerprints and labels
class TrainMolFPDataset(Dataset):
    def __init__(self, fps: list, labels: list):
        self.fps = fps
        self.labels = labels

    def __len__(self):
        return len(self.fps)

    def __getitem__(self, idx):
        return torch.tensor(self.fps[idx], dtype=torch.float32), torch.tensor(self.labels[idx], dtype=torch.float32)
    
    
# A dataset that is built using array of BB indices (e.g., [[0, 0, 1], [0, 0, 24], etc) and 3 dictionary of building blocks FPs
class CustomTrainBBFPDataset_v1(Dataset):
    def __init__(self, indices, bbs_1_fps, bbs_2_fps, bbs_3_fps, bbs_1_testfps, bbs_2_testfps, bbs_3_testfps, labels, set_labels):
        self.indices = indices
        self.bbs_1_fps = bbs_1_fps
        self.bbs_2_fps = bbs_2_fps
        self.bbs_3_fps = bbs_3_fps
        self.bbs_1_testfps = bbs_1_testfps
        self.bbs_2_testfps = bbs_2_testfps 
        self.bbs_3_testfps = bbs_3_testfps  
        self.labels = labels
        self.set_labels = set_labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        index = self.indices[idx]
        
        set = self.set_labels[idx]
        
        if set == 1: 
            # Fetch the fingerprints for each building block type
            fp1 = torch.tensor(self.bbs_1_fps[index[0]], dtype=torch.float32)
            fp2 = torch.tensor(self.bbs_2_fps[index[1]], dtype=torch.float32)
            fp3 = torch.tensor(self.bbs_3_fps[index[2]], dtype=torch.float32)
            
        if set == 0:
            fp1 = torch.tensor(self.bbs_1_testfps[index[0]], dtype=torch.float32)
            fp2 = torch.tensor(self.bbs_2_testfps[index[1]], dtype=torch.float32)
            fp3 = torch.tensor(self.bbs_3_testfps[index[2]], dtype=torch.float32)

        # Concatenate the fingerprints
        concatenated_fp = torch.cat((fp1, fp2, fp3), dim=0)
        
        return concatenated_fp, torch.tensor(self.labels[idx], dtype=torch.float32)

class CustomTrainBBFPDataset_v1_apdp(Dataset):
    def __init__(self, indices, bbs_1_fps, bbs_2_fps, bbs_3_fps, bbs_1_testfps, bbs_2_testfps, bbs_3_testfps, apdp1, apdp2, apdp3, labels, set_labels):
        self.indices = indices
        self.bbs_1_fps = bbs_1_fps
        self.bbs_2_fps = bbs_2_fps
        self.bbs_3_fps = bbs_3_fps
        self.bbs_1_testfps = bbs_1_testfps
        self.bbs_2_testfps = bbs_2_testfps 
        self.bbs_3_testfps = bbs_3_testfps 
        self.apdp1 = apdp1
        self.apdp2 = apdp2
        self.apdp3 = apdp3 
        self.labels = labels
        self.set_labels = set_labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        index = self.indices[idx]
        
        set = self.set_labels[idx]
        
        if set == 1: 
            # Fetch the fingerprints for each building block type
            fp1 = torch.tensor(self.bbs_1_fps[index[0]], dtype=torch.float32)
            fp2 = torch.tensor(self.bbs_2_fps[index[1]], dtype=torch.float32)
            fp3 = torch.tensor(self.bbs_3_fps[index[2]], dtype=torch.float32)
        
        if set == 0:
            fp1 = torch.tensor(self.bbs_1_testfps[index[0]], dtype=torch.float32)
            fp2 = torch.tensor(self.bbs_2_testfps[index[1]], dtype=torch.float32)
            fp3 = torch.tensor(self.bbs_3_testfps[index[2]], dtype=torch.float32)
            
            fa1 = torch.tensor(self.apdp1[index[4]], dtype=torch.float32)
            fa2 = torch.tensor(self.apdp2[index[5]], dtype=torch.float32)
            fa3 = torch.tensor(self.apdp3[index[6]], dtype=torch.float32)
            
            fp1 = (fp1 + fa1).clamp(max=1)
            fp2 = (fp2 + fa2).clamp(max=1)
            fp3 = (fp3 + fa3).clamp(max=1)

        # Concatenate the fingerprints
        concatenated_fp = torch.cat((fp1, fp2, fp3), dim=0)
        
        return concatenated_fp, torch.tensor(self.labels[idx], dtype=torch.float32)

    
# A dataset that is built using array of BB indices (e.g., [[0, 0, 1], [0, 0, 24], etc) and 3 dictionary of building blocks FPs
class CustomTrainBBFPDataset_v1_plip(Dataset):
    def __init__(self, indices, bbs_1_fps, bbs_2_fps, bbs_3_fps, bbs_1_testfps, bbs_2_testfps, bbs_3_testfps, labels, plip1, plip2, plip3, set_labels):
        self.indices = indices
        self.bbs_1_fps = bbs_1_fps
        self.bbs_2_fps = bbs_2_fps
        self.bbs_3_fps = bbs_3_fps
        self.bbs_1_testfps = bbs_1_testfps
        self.bbs_2_testfps = bbs_2_testfps 
        self.bbs_3_testfps = bbs_3_testfps  
        self.labels = labels
        self.set_labels = set_labels
        self.plip1 = plip1
        self.plip2 = plip2
        self.plip3 = plip3

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        index = self.indices[idx]
        
        set = self.set_labels[idx]
        
        plip1 = self.plip1[idx]
        plip2 = self.plip2[idx]
        plip3 = self.plip3[idx]
        
        if set == 1: 
            # Fetch the fingerprints for each building block type
            fp1 = torch.tensor(self.bbs_1_fps[index[0]], dtype=torch.float32)
            fp2 = torch.tensor(self.bbs_2_fps[index[1]], dtype=torch.float32)
            fp3 = torch.tensor(self.bbs_3_fps[index[2]], dtype=torch.float32)
            
        if set == 0:
            fp1 = torch.tensor(self.bbs_1_testfps[index[0]], dtype=torch.float32)
            fp2 = torch.tensor(self.bbs_2_testfps[index[1]], dtype=torch.float32)
            fp3 = torch.tensor(self.bbs_3_testfps[index[2]], dtype=torch.float32)
        
        plip1 = [int(bit) for bit in plip1] 
        plip1 = np.array(plip1, dtype=np.float32)
        
        plip2 = [int(bit) for bit in plip2]
        plip2 = np.array(plip2, dtype=np.float32)
        
        plip3 = [int(bit) for bit in plip3]  
        plip3 = np.array(plip3, dtype=np.float32)
        
        plip1 = torch.tensor(plip1, dtype=torch.float32)
        plip2 = torch.tensor(plip2, dtype=torch.float32) 
        plip3 = torch.tensor(plip3, dtype=torch.float32) 
        
        plip = (plip1+plip2+plip3).clamp(max=1)

        # Concatenate the fingerprints
        concatenated_fp = torch.cat((fp1, fp2, fp3, plip), dim=0)
        
        return concatenated_fp, torch.tensor(self.labels[idx], dtype=torch.float32)
    
class CustomTrainBBFPDataset_v1_plip_0(Dataset):
    def __init__(self, indices, bbs_1_fps, bbs_2_fps, bbs_3_fps, bbs_1_testfps, bbs_2_testfps, bbs_3_testfps, labels, plips1, set_labels):
        self.indices = indices
        self.bbs_1_fps = bbs_1_fps
        self.bbs_2_fps = bbs_2_fps
        self.bbs_3_fps = bbs_3_fps
        self.bbs_1_testfps = bbs_1_testfps
        self.bbs_2_testfps = bbs_2_testfps 
        self.bbs_3_testfps = bbs_3_testfps  
        self.labels = labels
        self.set_labels = set_labels
        self.plips1 = plips1

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        index = self.indices[idx]
        
        set = self.set_labels[idx]
        
        plip1 = self.plips1[idx]
        
        if set == 1: 
            # Fetch the fingerprints for each building block type
            fp1 = torch.tensor(self.bbs_1_fps[index[0]], dtype=torch.float32)
            fp2 = torch.tensor(self.bbs_2_fps[index[1]], dtype=torch.float32)
            fp3 = torch.tensor(self.bbs_3_fps[index[2]], dtype=torch.float32)
            
        if set == 0:
            fp1 = torch.tensor(self.bbs_1_testfps[index[0]], dtype=torch.float32)
            fp2 = torch.tensor(self.bbs_2_testfps[index[1]], dtype=torch.float32)
            fp3 = torch.tensor(self.bbs_3_testfps[index[2]], dtype=torch.float32)
        
        plip1 = [int(bit) for bit in plip1] 
        plip1 = np.array(plip1, dtype=np.float32)
        plip1 = torch.tensor(plip1, dtype=torch.float32)
        
        # Concatenate the fingerprints
        concatenated_fp = torch.cat((fp1, fp2, fp3, plip1), dim=0)
        
        return concatenated_fp, torch.tensor(self.labels[idx], dtype=torch.float32)