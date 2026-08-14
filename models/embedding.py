import torch
import torch.nn as nn

class SpectralSpatialEmbedding(nn.Module):
    def __init__(self, in_channels, embed_dim, patch_size=5):
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        
        # Spectral embedding: projects bands at each pixel to embed_dim
        # F = X @ We + b
        self.proj = nn.Linear(in_channels, embed_dim)
        
        # Positional embedding for the spatial tokens in the patch
        self.pos_embed = nn.Parameter(torch.zeros(1, patch_size * patch_size, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        """
        x: shape (B, C, P, P)
        Returns: shape (B, P*P, embed_dim)
        """
        B, C, P, P = x.shape
        # Flatten spatial dimensions: (B, C, P*P) -> transpose to (B, P*P, C)
        x = x.flatten(2).transpose(1, 2)
        
        # Project spectral dimension
        x = self.proj(x) # (B, P*P, embed_dim)
        
        # Add spatial positional embedding
        x = x + self.pos_embed
        return x
