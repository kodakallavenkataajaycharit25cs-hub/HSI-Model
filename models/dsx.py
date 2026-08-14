import torch
import torch.nn as nn

class DSXBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.channels = channels
        
        # Dual-Pooling Spectral Squeeze-Expansion
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
        
        # Dynamic Context Attention (1x1 convs to model local channel interactions)
        self.context_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        """
        x: shape (B, C, H, W)
        """
        B, C, H, W = x.shape
        
        # 1. Dual-pooling
        avg_pool = torch.mean(x, dim=[-2, -1]) # (B, C)
        max_pool = torch.amax(x, dim=[-2, -1]) # (B, C)
        
        # Combine dual pooling
        pool_sum = avg_pool + max_pool
        
        # Squeeze-Expansion weights
        weights = self.fc(pool_sum).view(B, C, 1, 1)
        
        # Scale channels
        scale_x = x * weights
        
        # 2. Dynamic Context Attention
        context = self.context_conv(scale_x)
        
        return scale_x + context
