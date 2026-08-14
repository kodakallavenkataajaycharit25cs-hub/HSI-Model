import torch
import torch.nn as nn

class ErrorAttentionModule(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # A simple lightweight module to refine the error map into an attention mask
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels // 4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 1, kernel_size=1),
            nn.Sigmoid() # Bounded to [0, 1]
        )

    def forward(self, x, recon_x, training=True):
        """
        x: original input patch (B, C, P, P)
        recon_x: reconstructed patch (B, C, P, P)
        training: if True, we can detach the error attention to prevent gradient collapse (Section 9)
        """
        # Absolute difference error map
        error_map = torch.abs(x - recon_x) # (B, C, P, P)
        
        # If training, detach to prevent backpropagation through the error attention map
        # which would otherwise train the model to reduce error on difficult (anomalous) regions
        if training:
            error_map_input = error_map.detach()
        else:
            error_map_input = error_map
            
        # Get spatial attention mask: shape (B, 1, P, P)
        attn_mask = self.conv(error_map_input)
        
        # Compute final anomaly score map for each pixel in the patch
        # Score = Mean error across channels weighted by the attention mask
        channel_error = error_map.mean(dim=1, keepdim=True) # (B, 1, P, P)
        anomaly_score_map = channel_error * (1.0 + attn_mask)
        
        return attn_mask, anomaly_score_map
