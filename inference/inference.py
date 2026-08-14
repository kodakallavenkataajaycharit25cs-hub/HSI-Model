import torch
import numpy as np
from tqdm import tqdm

def run_full_inference(model, data, config, device):
    """
    model: trained model
    data: shape (H, W, C) HSI cube
    config: configuration dict
    """
    model.eval()
    H, W, C = data.shape
    patch_size = config['model']['patch_size']
    half_p = patch_size // 2
    
    # Pad input data
    padded_data = np.pad(
        data, 
        ((half_p, half_p), (half_p, half_p), (0, 0)), 
        mode='reflect'
    )
    
    # Placeholders for outputs
    reconstructed_cube = np.zeros((H, W, C), dtype=np.float32)
    error_attention_map = np.zeros((H, W), dtype=np.float32)
    anomaly_score_map = np.zeros((H, W), dtype=np.float32)
    
    # Process pixel-by-pixel using batching
    batch_size = 256
    coords = [(y, x) for y in range(H) for x in range(W)]
    
    with torch.no_grad():
        for i in range(0, len(coords), batch_size):
            batch_coords = coords[i : i + batch_size]
            patches = []
            
            for y, x in batch_coords:
                py = y + half_p
                px = x + half_p
                patch = padded_data[py - half_p : py + half_p + 1,
                                    px - half_p : px + half_p + 1, :]
                patches.append(patch)
                
            # Stack patches and permute to (B, C, P, P)
            patches_t = torch.from_numpy(np.array(patches)).permute(0, 3, 1, 2).float().to(device)
            
            # Forward pass (training=False ensures error attention uses current map)
            output = model(patches_t, training=False)
            
            recon_patches = output['recon_x'].cpu().numpy() # (B, C, P, P)
            attn_masks = output['attn_mask'].cpu().numpy() # (B, 1, P, P)
            anomaly_scores = output['anomaly_score'].cpu().numpy() # (B, 1, P, P)
            
            # Extract center pixel for each patch in batch
            for idx, (y, x) in enumerate(batch_coords):
                # Center pixel index in patch
                reconstructed_cube[y, x, :] = recon_patches[idx, :, half_p, half_p]
                error_attention_map[y, x] = attn_masks[idx, 0, half_p, half_p]
                anomaly_score_map[y, x] = anomaly_scores[idx, 0, half_p, half_p]
                
    # Calculate base reconstruction error map
    # Absolute difference summed/mean over channels
    reconstruction_error_map = np.mean(np.abs(data - reconstructed_cube), axis=-1)
    
    return {
        'reconstructed_cube': reconstructed_cube,
        'reconstruction_error_map': reconstruction_error_map,
        'error_attention_map': error_attention_map,
        'anomaly_score_map': anomaly_score_map
    }
