import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class HSIPatchDataset(Dataset):
    def __init__(self, data, indices, patch_size=5):
        """
        data: shape (H, W, C) normalized HSI cube
        indices: list of (y, x) coordinates for this split
        patch_size: size of the spatial patch
        """
        self.data = data
        self.indices = indices
        self.patch_size = patch_size
        self.half_p = patch_size // 2
        
        # Pad data to handle border patches
        self.padded_data = np.pad(
            data, 
            ((self.half_p, self.half_p), (self.half_p, self.half_p), (0, 0)), 
            mode='reflect'
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        y, x = self.indices[idx]
        # Adjust y and x for the padded data
        py = y + self.half_p
        px = x + self.half_p
        
        # Extract patch of shape (patch_size, patch_size, C)
        patch = self.padded_data[py - self.half_p : py + self.half_p + 1,
                                 px - self.half_p : px + self.half_p + 1, :]
        
        # Convert to tensor: shape (C, patch_size, patch_size) or (patch_size, patch_size, C)
        # Typically PyTorch expects (C, H, W)
        patch_tensor = torch.from_numpy(patch).permute(2, 0, 1).float()
        
        # For training/validation, we return the patch (the input is also the reconstruction target)
        return patch_tensor, torch.tensor([y, x], dtype=torch.long)

def get_train_val_loaders(data, config):
    H, W, C = data.shape
    patch_size = config['model']['patch_size']
    batch_size = config['training']['batch_size']
    val_split = config['training']['val_split']
    
    # Generate all coordinates
    all_coords = []
    for y in range(H):
        for x in range(W):
            all_coords.append((y, x))
            
    # Contiguous spatial block validation split
    # Let's carve out a block in the bottom-right corner
    val_h = int(H * np.sqrt(val_split))
    val_w = int(W * np.sqrt(val_split))
    
    train_coords = []
    val_coords = []
    
    for y, x in all_coords:
        if y >= (H - val_h) and x >= (W - val_w):
            val_coords.append((y, x))
        else:
            train_coords.append((y, x))
            
    print(f"Total pixels: {H*W} | Train pixels: {len(train_coords)} | Val pixels: {len(val_coords)}")
    
    train_dataset = HSIPatchDataset(data, train_coords, patch_size=patch_size)
    val_dataset = HSIPatchDataset(data, val_coords, patch_size=patch_size)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    
    return train_loader, val_loader
