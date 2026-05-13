import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Attention modules
class AttentionModule(nn.Module):
    def __init__(self, input_dim):
        super(AttentionModule, self).__init__()
        self.attention_weights = nn.Linear(input_dim, 1)

    def forward(self, inputs):
        weights = F.softmax(self.attention_weights(inputs), dim=0)
        return (inputs * weights).sum(dim=0)

# Models that uses fingerprints from 3 building blocks to predict one target
class BBFP_SimpleNN(nn.Module):
    def __init__(self, fingerprint_length, num_bb=3):
        super(BBFP_SimpleNN, self).__init__()
        self.fc1 = nn.Linear(fingerprint_length * num_bb, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))
        return x

class BBFP_NN_v1(nn.Module):
    def __init__(self, fingerprint_length, num_bb=3):
        super(BBFP_NN_v1, self).__init__()
        self.fc1 = nn.Linear(fingerprint_length * num_bb, 1024)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(1024, 512)
        self.dropout2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(512, 256)
        self.dropout3 = nn.Dropout(0.5)
        self.fc4 = nn.Linear(256, 1)

    def forward(self, x):
        x = self.dropout1(F.relu(self.fc1(x)))
        x = self.dropout2(F.relu(self.fc2(x)))
        x = self.dropout3(F.relu(self.fc3(x)))
        x = torch.sigmoid(self.fc4(x))
        return x
    
class BBFP_NN_v1_analog(nn.Module): # this is the non-invariant analog on bbfp_perminvarNN_v3
    def __init__(self, fingerprint_length, num_bb=3):
        super(BBFP_NN_v1_analog, self).__init__()
        self.fc1 = nn.Linear(fingerprint_length * num_bb, 1024)
        # self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(1024, 512)
        # self.dropout2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(512, 256)
        # self.dropout3 = nn.Dropout(0.5)
        self.fc4 = nn.Linear(256, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        # x = torch.sigmoid(self.fc4(x))
        return x

class BBFP_PermInvarNN_v1(nn.Module): # Set neural network for permutation invariant
    def __init__(self, fingerprint_length):
        super(BBFP_PermInvarNN_v1, self).__init__()
        self.fp_length = fingerprint_length
        # Shared layers for the second and third building blocks
        self.shared_fc = nn.Linear(fingerprint_length, 512)
        
        # Individual layer for the first building block
        self.fc1_bb1 = nn.Linear(fingerprint_length, 512)
        
        # Following layers process the combined information
        self.fc2 = nn.Linear(512 * 2, 256)  # Input size doubled due to combination of bb1 and aggregated bb2&3
        self.fc3 = nn.Linear(256, 1)

    def forward(self, x):
        # Split the concatenated input tensor into three parts
        bb1 = x[:, :self.fp_length]  # First bits for bb1
        bb2 = x[:, self.fp_length:self.fp_length*2]  # Next bits for bb2
        bb3 = x[:, self.fp_length*2:]  # Last bits for bb3

        # Process bb1 through its dedicated layer
        bb1_processed = F.relu(self.fc1_bb1(bb1))

        # Apply shared layer to bb2 and bb3
        bb2_processed = F.relu(self.shared_fc(bb2))
        bb3_processed = F.relu(self.shared_fc(bb3))

        # Sum the features of bb2 and bb3 due to permutation invariance
        aggregated_bb2_bb3 = bb2_processed + bb3_processed

        # Concatenate bb1_processed and aggregated_bb2_bb3
        combined_features = torch.cat((bb1_processed, aggregated_bb2_bb3), dim=1)

        # Further processing the combined features
        x = F.relu(self.fc2(combined_features))
        x = torch.sigmoid(self.fc3(x))
        return x
    
class BBFP_PermInvarNN_v2(nn.Module): # Neural network for permutation invariant
    def __init__(self, fingerprint_length):
        super(BBFP_PermInvarNN_v2, self).__init__()
        self.fp_length = fingerprint_length
        # Shared layers for the all building blocks
        self.shared_fc = nn.Linear(fingerprint_length, 512)
        
        # Following layers process the combined information
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 1)

    def forward(self, x):
        # Split the concatenated input tensor into three parts
        bb1 = x[:, :self.fp_length]  # First bits for bb1
        bb2 = x[:, self.fp_length:self.fp_length*2]  # Next bits for bb2
        bb3 = x[:, self.fp_length*2:]  # Last bits for bb3

        # Process bb1 through its dedicated layer
        bb1_processed = F.relu(self.shared_fc(bb1))
        bb2_processed = F.relu(self.shared_fc(bb2))
        bb3_processed = F.relu(self.shared_fc(bb3))

        # Sum the features of bb2 and bb3 due to permutation invariance
        aggregated_bbs = bb1_processed + bb2_processed + bb3_processed

        # Further processing the combined features
        x = F.relu(self.fc2(aggregated_bbs))
        x = torch.sigmoid(self.fc3(x))
        return x

class BBFP_PermInvarNN_v3(nn.Module): # Neural network for permutation invariant
    def __init__(self, fingerprint_length):
        super(BBFP_PermInvarNN_v3, self).__init__()
        self.fp_length = fingerprint_length

        # Shared layers for the second and third building blocks
        self.shared_fc = nn.Linear(fingerprint_length, fingerprint_length)
        # Individual layer for the first building block
        self.fc1_bb1 = nn.Linear(fingerprint_length, fingerprint_length)
        # Attention layer
        self.attention = AttentionModule(fingerprint_length)
        
        # Following layers process the combined information
        self.fc2 = nn.Linear(fingerprint_length * 2, fingerprint_length)  # Input size doubled due to combination of bb1 and aggregated bb2&3
        self.fc3 = nn.Linear(fingerprint_length, fingerprint_length // 2)
        self.fc4 = nn.Linear(fingerprint_length // 2, fingerprint_length // 4)
        self.fc5 = nn.Linear(fingerprint_length // 4, 1)

    def forward(self, x):
        # Split the concatenated input tensor into three parts
        bb1 = x[:, :self.fp_length]  # First bits for bb1
        bb2 = x[:, self.fp_length:self.fp_length*2]  # Next bits for bb2
        bb3 = x[:, self.fp_length*2:]  # Last bits for bb3

        # Process bb1 through its dedicated layer
        bb1_processed = F.relu(self.fc1_bb1(bb1))

        # Apply shared layer to bb2 and bb3
        bb2_processed = F.relu(self.shared_fc(bb2))
        bb3_processed = F.relu(self.shared_fc(bb3))

        # Use attention on bb2 and bb3
        aggregated_bb2_bb3 = self.attention(torch.stack([bb2_processed, bb3_processed]))

        # Concatenate bb1_processed and aggregated_bb2_bb3
        combined_features = torch.cat((bb1_processed, aggregated_bb2_bb3), dim=1)

        # Further processing the combined features
        x = F.relu(self.fc2(combined_features))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = self.fc5(x)
        return x
    
class BBFP_PermInvarNN_v4(nn.Module):
    def __init__(self, fingerprint_length):
        super(BBFP_PermInvarNN_v4, self).__init__()
        self.fp_length = fingerprint_length

        # Shared layers for the second and third building blocks
        self.shared_fc = nn.Linear(fingerprint_length, fingerprint_length)
        self.shared_bn = nn.BatchNorm1d(fingerprint_length)  # Batch norm for shared_fc

        # Individual layer for the first building block
        self.fc1_bb1 = nn.Linear(fingerprint_length, fingerprint_length)
        self.bn1_bb1 = nn.BatchNorm1d(fingerprint_length)  # Batch norm for fc1_bb1

        # Attention layer
        self.attention = AttentionModule(fingerprint_length)

        # Following layers process the combined information
        self.fc2 = nn.Linear(fingerprint_length * 2, fingerprint_length)  # Input size doubled due to combination of bb1 and aggregated bb2&3
        self.bn2 = nn.BatchNorm1d(fingerprint_length)  # Batch norm for fc2
        self.fc3 = nn.Linear(fingerprint_length, fingerprint_length // 2)
        self.bn3 = nn.BatchNorm1d(fingerprint_length // 2)  # Batch norm for fc3
        self.fc4 = nn.Linear(fingerprint_length // 2, fingerprint_length // 4)
        self.bn4 = nn.BatchNorm1d(fingerprint_length // 4)  # Batch norm for fc4
        self.fc5 = nn.Linear(fingerprint_length // 4, 1)

    def forward(self, x):
        # Split the concatenated input tensor into three parts
        bb1 = x[:, :self.fp_length]  # First bits for bb1
        bb2 = x[:, self.fp_length:self.fp_length*2]  # Next bits for bb2
        bb3 = x[:, self.fp_length*2:]  # Last bits for bb3

        # Process bb1 through its dedicated layer
        bb1_processed = F.relu(self.bn1_bb1(self.fc1_bb1(bb1)))

        # Apply shared layer to bb2 and bb3
        bb2_processed = F.relu(self.shared_bn(self.shared_fc(bb2)))
        bb3_processed = F.relu(self.shared_bn(self.shared_fc(bb3)))

        # Use attention on bb2 and bb3
        aggregated_bb2_bb3 = self.attention(torch.stack([bb2_processed, bb3_processed]))

        # Concatenate bb1_processed and aggregated_bb2_bb3
        combined_features = torch.cat((bb1_processed, aggregated_bb2_bb3), dim=1)

        # Further processing the combined features
        x = F.relu(self.bn2(self.fc2(combined_features)))
        x = F.relu(self.bn3(self.fc3(x)))
        x = F.relu(self.bn4(self.fc4(x)))
        x = self.fc5(x)
        return x

# Models that uses fingerprints of molecules to predict one target
class MolFP_SimpleNN(nn.Module):
    def __init__(self, fingerprint_length):
        super(MolFP_SimpleNN, self).__init__()
        self.fc1 = nn.Linear(fingerprint_length, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 256)
        self.fc4 = nn.Linear(256, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = torch.sigmoid(self.fc4(x))
        return x
    
class BBFP_PermInvarNN_v3_ReadCount(nn.Module): # Neural network for permutation invariant for predicting read counts
    def __init__(self, fingerprint_length):
        super(BBFP_PermInvarNN_v3, self).__init__()
        self.fp_length = fingerprint_length

        # Shared layers for the second and third building blocks
        self.shared_fc = nn.Linear(fingerprint_length, fingerprint_length)
        # Individual layer for the first building block
        self.fc1_bb1 = nn.Linear(fingerprint_length, fingerprint_length)
        # Attention layer
        self.attention = AttentionModule(fingerprint_length)
        
        # Following layers process the combined information
        self.fc2 = nn.Linear(fingerprint_length * 2, fingerprint_length)  # Input size doubled due to combination of bb1 and aggregated bb2&3
        self.fc3 = nn.Linear(fingerprint_length, fingerprint_length // 2)
        self.fc4 = nn.Linear(fingerprint_length // 2, fingerprint_length // 4)
        self.fc5 = nn.Linear(fingerprint_length // 4, 1)

    def forward(self, x):
        # Split the concatenated input tensor into three parts
        bb1 = x[:, :self.fp_length]  # First bits for bb1
        bb2 = x[:, self.fp_length:self.fp_length*2]  # Next bits for bb2
        bb3 = x[:, self.fp_length*2:]  # Last bits for bb3

        # Process bb1 through its dedicated layer
        bb1_processed = F.relu(self.fc1_bb1(bb1))

        # Apply shared layer to bb2 and bb3
        bb2_processed = F.relu(self.shared_fc(bb2))
        bb3_processed = F.relu(self.shared_fc(bb3))

        # Use attention on bb2 and bb3
        aggregated_bb2_bb3 = self.attention(torch.stack([bb2_processed, bb3_processed]))

        # Concatenate bb1_processed and aggregated_bb2_bb3
        combined_features = torch.cat((bb1_processed, aggregated_bb2_bb3), dim=1)

        # Further processing the combined features
        x = F.relu(self.fc2(combined_features))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = self.fc5(x)
        return x
    
    
    
# scanning different number of layers
class BBFP_PermInvarNN_v3_small(nn.Module): # Neural network for permutation invariant
    def __init__(self, fingerprint_length):
        super(BBFP_PermInvarNN_v3_small, self).__init__()
        self.fp_length = fingerprint_length

        # Shared layers for the second and third building blocks
        self.shared_fc = nn.Linear(fingerprint_length, fingerprint_length)
        # Individual layer for the first building block
        self.fc1_bb1 = nn.Linear(fingerprint_length, fingerprint_length)
        # Attention layer
        self.attention = AttentionModule(fingerprint_length)
        
        # Following layers process the combined information
        self.fc2 = nn.Linear(fingerprint_length * 2, fingerprint_length // 2)
        self.fc3 = nn.Linear(fingerprint_length // 2, 1)
        # self.fc2 = nn.Linear(fingerprint_length * 2, fingerprint_length)  # Input size doubled due to combination of bb1 and aggregated bb2&3
        # self.fc3 = nn.Linear(fingerprint_length, fingerprint_length // 2)
        # self.fc4 = nn.Linear(fingerprint_length // 2, fingerprint_length // 4)
        # self.fc5 = nn.Linear(fingerprint_length // 4, 1)

    def forward(self, x):
        # Split the concatenated input tensor into three parts
        bb1 = x[:, :self.fp_length]  # First bits for bb1
        bb2 = x[:, self.fp_length:self.fp_length*2]  # Next bits for bb2
        bb3 = x[:, self.fp_length*2:]  # Last bits for bb3

        # Process bb1 through its dedicated layer
        bb1_processed = F.relu(self.fc1_bb1(bb1))

        # Apply shared layer to bb2 and bb3
        bb2_processed = F.relu(self.shared_fc(bb2))
        bb3_processed = F.relu(self.shared_fc(bb3))

        # Use attention on bb2 and bb3
        aggregated_bb2_bb3 = self.attention(torch.stack([bb2_processed, bb3_processed]))

        # Concatenate bb1_processed and aggregated_bb2_bb3
        combined_features = torch.cat((bb1_processed, aggregated_bb2_bb3), dim=1)

        # Further processing the combined features
        x = F.relu(self.fc2(combined_features))
        # x = F.relu(self.fc3(x))
        # x = F.relu(self.fc4(x))
        x = self.fc3(x)
        return x


class BBFP_PermInvarNN_v3_big(nn.Module): # Neural network for permutation invariant
    def __init__(self, fingerprint_length):
        super(BBFP_PermInvarNN_v3_big, self).__init__()
        self.fp_length = fingerprint_length

        # Shared layers for the second and third building blocks
        self.shared_fc = nn.Linear(fingerprint_length, fingerprint_length)
        # Individual layer for the first building block
        self.fc1_bb1 = nn.Linear(fingerprint_length, fingerprint_length)
        # Attention layer
        self.attention = AttentionModule(fingerprint_length)
        
        # Following layers process the combined information
        self.fc2 = nn.Linear(fingerprint_length * 2, fingerprint_length)  # Input size doubled due to combination of bb1 and aggregated bb2&3
        self.fc3 = nn.Linear(fingerprint_length, fingerprint_length // 2)
        self.fc4 = nn.Linear(fingerprint_length // 2, fingerprint_length // 4)
        self.fc5 = nn.Linear(fingerprint_length // 4, fingerprint_length // 8)
        self.fc6 = nn.Linear(fingerprint_length // 8, fingerprint_length // 16) 
        self.fc7 = nn.Linear(fingerprint_length // 16, fingerprint_length // 32)
        self.fc8 = nn.Linear(fingerprint_length // 32, fingerprint_length // 64) 
        self.fc9 = nn.Linear(fingerprint_length // 64, fingerprint_length // 128)
        self.fc10 = nn.Linear(fingerprint_length // 128, fingerprint_length // 256)
        self.fc11 = nn.Linear(fingerprint_length // 256, fingerprint_length // 512) 
        self.fc12 = nn.Linear(fingerprint_length // 512, 1)

    def forward(self, x):
        # Split the concatenated input tensor into three parts
        bb1 = x[:, :self.fp_length]  # First bits for bb1
        bb2 = x[:, self.fp_length:self.fp_length*2]  # Next bits for bb2
        bb3 = x[:, self.fp_length*2:]  # Last bits for bb3

        # Process bb1 through its dedicated layer
        bb1_processed = F.relu(self.fc1_bb1(bb1))

        # Apply shared layer to bb2 and bb3
        bb2_processed = F.relu(self.shared_fc(bb2))
        bb3_processed = F.relu(self.shared_fc(bb3))

        # Use attention on bb2 and bb3
        aggregated_bb2_bb3 = self.attention(torch.stack([bb2_processed, bb3_processed]))

        # Concatenate bb1_processed and aggregated_bb2_bb3
        combined_features = torch.cat((bb1_processed, aggregated_bb2_bb3), dim=1)

        # Further processing the combined features
        x = F.relu(self.fc2(combined_features))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = F.relu(self.fc5(x))
        x = F.relu(self.fc6(x))
        x = F.relu(self.fc7(x))
        x = F.relu(self.fc8(x))
        x = F.relu(self.fc9(x))
        x = F.relu(self.fc10(x))
        x = F.relu(self.fc11(x))
        x = self.fc12(x)
        return x
    

class BBFP_PermInvarNN_v3_physics(nn.Module): # Neural network for permutation invariant
    def __init__(self, fingerprint_length, plip_length):
        super(BBFP_PermInvarNN_v3_physics, self).__init__()
        self.fp_length = fingerprint_length
        self.p_length = plip_length

        # Shared layers for the second and third building blocks
        self.shared_fc = nn.Linear(self.fp_length, self.fp_length)
        # Individual layer for the first building block
        self.fc1_bb1 = nn.Linear(self.fp_length, self.fp_length)
        # Attention layer
        self.attention = AttentionModule(fingerprint_length)
        
        # Following layers process the combined information
        self.fc2 = nn.Linear((self.fp_length * 2) + self.p_length, ((self.fp_length * 2) + self.p_length) // 2)  # Input size doubled due to combination of bb1 and aggregated bb2&3
        self.fc3 = nn.Linear(((self.fp_length * 2) + self.p_length) // 2, ((self.fp_length * 2) + self.p_length) // 4)
        self.fc4 = nn.Linear(((self.fp_length * 2) + self.p_length) // 4, ((self.fp_length * 2) + self.p_length) // 8)
        self.fc5 = nn.Linear(((self.fp_length * 2) + self.p_length) // 8, 1)

    def forward(self, x):
        # Split the concatenated input tensor into three parts
        bb1 = x[:, :self.fp_length]  # First bits for bb1
        bb2 = x[:, self.fp_length:self.fp_length*2]  # Next bits for bb2
        bb3 = x[:, self.fp_length*2:self.fp_length*3]  # Next bits for bb3
        plip = x[:, self.fp_length*3:self.fp_length*3+self.p_length]  # Last bits for bb3

        # Process bb1 through its dedicated layer
        bb1_processed = F.relu(self.fc1_bb1(bb1))

        # Apply shared layer to bb2 and bb3
        bb2_processed = F.relu(self.shared_fc(bb2))
        bb3_processed = F.relu(self.shared_fc(bb3))

        # Use attention on bb2 and bb3
        aggregated_bb2_bb3 = self.attention(torch.stack([bb2_processed, bb3_processed]))

        # Concatenate bb1_processed and aggregated_bb2_bb3
        combined_features = torch.cat((bb1_processed, aggregated_bb2_bb3, plip), dim=1)

        # Further processing the combined features
        x = F.relu(self.fc2(combined_features))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = self.fc5(x)
        return x