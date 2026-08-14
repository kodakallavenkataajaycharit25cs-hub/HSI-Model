import torch
import torch.nn as nn
import torch.nn.functional as F

class MemoryBottleneck(nn.Module):
    def __init__(self, memory_size=100, feature_dim=64, sparse_threshold=0.01):
        super().__init__()
        self.memory_size = memory_size
        self.feature_dim = feature_dim
        self.sparse_threshold = sparse_threshold
        
        # Memory parameter: (memory_size, feature_dim)
        self.memory = nn.Parameter(torch.zeros(memory_size, feature_dim))
        nn.init.xavier_uniform_(self.memory)

    def forward(self, z):
        """
        z: shape (B, N, D)
        Returns:
            recon_z: reconstructed features (B, N, D)
            attn_weights: memory addressing weights (B, N, memory_size)
            entropy: entropy loss of addressing weights (scalar tensor)
        """
        B, N, D = z.shape
        
        # Dot product similarity: (B, N, D) @ (D, memory_size) -> (B, N, memory_size)
        # Normalize keys and queries for cosine similarity or scale dot product
        z_norm = F.normalize(z, dim=-1)
        mem_norm = F.normalize(self.memory, dim=-1)
        
        logits = torch.matmul(z_norm, mem_norm.transpose(0, 1)) # (B, N, memory_size)
        attn_weights = F.softmax(logits, dim=-1) # (B, N, memory_size)
        
        # Apply sparse addressing (MemAE hard-thresholding)
        # We subtract threshold and clip to 0, then re-normalize
        w_sparse = torch.clamp(attn_weights - self.sparse_threshold, min=0.0)
        w_sparse = w_sparse / (w_sparse.sum(dim=-1, keepdim=True) + 1e-12)
        
        # Reconstruct features: (B, N, memory_size) @ (memory_size, D) -> (B, N, D)
        recon_z = torch.matmul(w_sparse, self.memory)
        
        # Compute entropy of weights: - sum(w * log(w))
        # Use w_sparse to regularize sparsity
        entropy = -torch.sum(w_sparse * torch.log(w_sparse + 1e-12), dim=-1).mean()
        
        return recon_z, w_sparse, entropy

class ReconstructionDecoder(nn.Module):
    def __init__(self, embed_dim, out_channels, patch_size=5, memory_size=100, sparse_threshold=0.01, use_memory=True):
        super().__init__()
        self.patch_size = patch_size
        self.use_memory = use_memory
        
        if use_memory:
            self.memory_bottleneck = MemoryBottleneck(
                memory_size=memory_size, 
                feature_dim=embed_dim, 
                sparse_threshold=sparse_threshold
            )
            
        # Decoder CNN network to map embed_dim -> out_channels
        # Since we use spatial patches (e.g. 5x5), we can use transposes or double convs
        self.decoder = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(embed_dim * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim * 2, out_channels, kernel_size=1)
        )

    def forward(self, x):
        """
        x: shape (B, N, D) where N = P*P
        Returns:
            recon_x: reconstructed HSI patch (B, C, P, P)
            entropy: memory entropy loss (if use_memory)
        """
        B, N, D = x.shape
        P = self.patch_size
        
        entropy = torch.tensor(0.0, device=x.device)
        if self.use_memory:
            x, w, entropy = self.memory_bottleneck(x)
            
        # Reshape to 2D spatial feature map: (B, D, P, P)
        # N = P*P, D = embed_dim
        x_2d = x.transpose(1, 2).view(B, D, P, P)
        
        recon_x = self.decoder(x_2d) # (B, C, P, P)
        return recon_x, entropy
