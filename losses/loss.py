import torch
import torch.nn as nn

class HSITotalLoss(nn.Module):
    def __init__(self, entropy_weight=0.0002):
        super().__init__()
        self.entropy_weight = entropy_weight
        self.mse = nn.MSELoss()

    def forward(self, x, model_output):
        recon_x = model_output['recon_x']
        entropy_loss = model_output['entropy_loss']
        
        # Reconstruction Loss (L_rec)
        rec_loss = self.mse(recon_x, x)
        
        # Total Loss = L_rec + lambda_entropy * L_entropy
        total_loss = rec_loss + self.entropy_weight * entropy_loss
        
        return {
            'loss': total_loss,
            'rec_loss': rec_loss,
            'entropy_loss': entropy_loss
        }
