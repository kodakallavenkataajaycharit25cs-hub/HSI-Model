import torch
import torch.nn as nn
import torch.nn.functional as F

class GlobalAttention(nn.Module):
    def __init__(self, dim, num_heads=4, pool_stride=2):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.pool_stride = pool_stride
        
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        
        # Stride pooling to reduce keys/values for global efficiency (Section 10)
        self.pool = nn.AvgPool1d(kernel_size=pool_stride, stride=pool_stride) if pool_stride > 1 else None
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        """
        x: shape (B, N, D) where N = P*P
        """
        B, N, D = x.shape
        head_dim = D // self.num_heads
        
        q = self.q(x).view(B, N, self.num_heads, head_dim).transpose(1, 2) # (B, h, N, d)
        
        # Apply pooling to keys and values for efficiency
        if self.pool is not None and N > self.pool_stride:
            # transpose to (B, D, N) for AvgPool1d
            x_trans = x.transpose(1, 2)
            x_pooled = self.pool(x_trans).transpose(1, 2) # (B, N_pooled, D)
            k = self.k(x_pooled).view(B, -1, self.num_heads, head_dim).transpose(1, 2) # (B, h, N_pooled, d)
            v = self.v(x_pooled).view(B, -1, self.num_heads, head_dim).transpose(1, 2)
        else:
            k = self.k(x).view(B, N, self.num_heads, head_dim).transpose(1, 2)
            v = self.v(x).view(B, N, self.num_heads, head_dim).transpose(1, 2)
            
        # Attention: Q @ K^T
        attn = (q @ k.transpose(-2, -1)) * (head_dim ** -0.5)
        attn = F.softmax(attn, dim=-1)
        
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj(out)

class LocalWindowAttention(nn.Module):
    def __init__(self, dim, num_heads=4, patch_size=5, local_size=3):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.local_size = local_size
        
        # Compute local mask to restrict attention to a local_size x local_size center window
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        
        # Create mask
        mask = torch.zeros(patch_size, patch_size, dtype=torch.bool)
        half_p = patch_size // 2
        half_l = local_size // 2
        mask[half_p - half_l : half_p + half_l + 1, half_p - half_l : half_p + half_l + 1] = True
        self.register_buffer("local_indices", mask.flatten())

    def forward(self, x):
        """
        x: shape (B, N, D) where N = P*P
        Only the tokens in the local mask participate in key/value attention
        """
        B, N, D = x.shape
        head_dim = D // self.num_heads
        
        q = self.q(x).view(B, N, self.num_heads, head_dim).transpose(1, 2) # (B, h, N, d)
        
        # Mask out non-local keys and values
        local_x = x[:, self.local_indices, :] # (B, N_local, D)
        
        k = self.k(local_x).view(B, -1, self.num_heads, head_dim).transpose(1, 2) # (B, h, N_local, d)
        v = self.v(local_x).view(B, -1, self.num_heads, head_dim).transpose(1, 2)
        
        attn = (q @ k.transpose(-2, -1)) * (head_dim ** -0.5)
        attn = F.softmax(attn, dim=-1)
        
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj(out)

class SpatialSpectralAttentionFusion(nn.Module):
    def __init__(self, dim, num_heads=4, patch_size=5, pool_stride=2):
        super().__init__()
        self.global_attn = GlobalAttention(dim, num_heads, pool_stride)
        self.local_attn = LocalWindowAttention(dim, num_heads, patch_size, local_size=3)
        
        # Fusion projection: maps concatenated features back to dim
        self.fusion = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        """
        x: shape (B, N, D)
        """
        g_feat = self.global_attn(x)
        l_feat = self.local_attn(x)
        
        fused = torch.cat([g_feat, l_feat], dim=-1)
        return x + self.fusion(fused)
