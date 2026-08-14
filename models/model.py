import torch
import torch.nn as nn
from .embedding import SpectralSpatialEmbedding
from .dsx import DSXBlock
from .attention import SpatialSpectralAttentionFusion, LocalWindowAttention
from .transformer import TransformerEncoder
from .decoder import ReconstructionDecoder
from .error_attention import ErrorAttentionModule

class HSITransformerAD(nn.Module):
    def __init__(self, in_channels, config, stage=4):
        super().__init__()
        self.stage = stage
        self.patch_size = config['model']['patch_size']
        self.embed_dim = config['model']['embed_dim']
        num_heads = config['model']['num_heads']
        num_layers = config['model']['num_layers']
        dsx_reduction = config['model']['dsx_reduction']
        global_pool_stride = config['model']['global_pool_stride']
        
        # Memory bottleneck parameters (Section 9 mitigation)
        # In stage 1, 2, 3 we use memory bottleneck if enabled in config, or we can force simple decoder.
        # Let's align with config or stage settings:
        use_memory = config['mitigation']['use_memory_bottleneck'] if stage >= 3 else False
        memory_size = config['mitigation']['memory_size']
        sparse_threshold = config['mitigation']['sparse_threshold']
        
        # 1. DSX block for spectral enhancement (All stages)
        self.dsx = DSXBlock(channels=in_channels, reduction=dsx_reduction)
        
        # 2. Spectral Embedding (All stages)
        self.embedding = SpectralSpatialEmbedding(
            in_channels=in_channels, 
            embed_dim=self.embed_dim, 
            patch_size=self.patch_size
        )
        
        # 3. Attention modules based on stage
        if stage == 2:
            # Stage 2: Local attention only
            self.local_attn = LocalWindowAttention(
                dim=self.embed_dim, 
                num_heads=num_heads, 
                patch_size=self.patch_size,
                local_size=3
            )
        elif stage >= 3:
            # Stage 3 & 4: Local + Global attention fusion
            self.attention_fusion = SpatialSpectralAttentionFusion(
                dim=self.embed_dim, 
                num_heads=num_heads, 
                patch_size=self.patch_size,
                pool_stride=global_pool_stride
            )
            
            # Transformer encoder is used in Stage 3 & 4
            self.transformer_encoder = TransformerEncoder(
                dim=self.embed_dim, 
                num_heads=num_heads, 
                num_layers=num_layers
            )
        
        # 4. Reconstruction Decoder (All stages)
        self.decoder = ReconstructionDecoder(
            embed_dim=self.embed_dim, 
            out_channels=in_channels, 
            patch_size=self.patch_size,
            memory_size=memory_size,
            sparse_threshold=sparse_threshold,
            use_memory=use_memory
        )
        
        # 5. Error Attention Module (Stage 4 only)
        if stage >= 4:
            self.error_attention = ErrorAttentionModule(channels=in_channels)

    def forward(self, x, training=True):
        """
        x: input patches of shape (B, C, P, P)
        """
        # Step 1: DSX Block
        feat = self.dsx(x)
        
        # Step 2: Embedding
        embedded = self.embedding(feat)
        
        # Step 3: Attention processing based on stage
        if self.stage == 1:
            # Stage 1: Bypass attention completely
            attn_out = embedded
        elif self.stage == 2:
            # Stage 2: Local window attention only
            attn_out = embedded + self.local_attn(embedded)
        else:
            # Stage 3 & 4: Full global-local fusion and transformer encoding
            fused = self.attention_fusion(embedded)
            attn_out = self.transformer_encoder(fused)
            
        # Step 4: Decode to reconstruct patch
        recon_x, entropy = self.decoder(attn_out)
        
        # Step 5: Score Map Generation
        if self.stage >= 4:
            # Stage 4: Compute bounded error attention map
            attn_mask, anomaly_score = self.error_attention(x, recon_x, training=training)
        else:
            # Stages 1, 2, 3: No error attention. 
            # Use raw mean absolute error as score and a dummy mask
            attn_mask = torch.zeros(x.size(0), 1, self.patch_size, self.patch_size, device=x.device)
            # MAE map
            anomaly_score = torch.mean(torch.abs(x - recon_x), dim=1, keepdim=True)
            
        return {
            'recon_x': recon_x,
            'entropy_loss': entropy,
            'attn_mask': attn_mask,
            'anomaly_score': anomaly_score
        }
