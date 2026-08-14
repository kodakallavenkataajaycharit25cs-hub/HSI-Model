import scipy.io
import numpy as np
import os

def load_hsi_data(config, dataset_name):
    ds_config = config['datasets'][dataset_name]
    data_path = ds_config['data_path']
    gt_path = ds_config['gt_path']
    data_key = ds_config['data_key']
    gt_key = ds_config['gt_key']
    
    # Load .mat files
    if not os.path.exists(data_path):
        # Check parent dir or absolute paths
        raise FileNotFoundError(f"Data file not found at {data_path}")
        
    data_mat = scipy.io.loadmat(data_path)
    gt_mat = scipy.io.loadmat(gt_path)
    
    data = data_mat[data_key].astype(np.float32)
    gt = gt_mat[gt_key].astype(np.int32)
    
    # Apply spatial crop if specified
    if ds_config.get('crop_size') is not None:
        c = ds_config['crop_size']
        data = data[0:c, 0:c, :]
        if gt.shape != (c, c):
            # In San Diego, PlaneGT is already 100x100, no crop needed for gt if shape matches
            if gt.shape[0] > c or gt.shape[1] > c:
                gt = gt[0:c, 0:c]
                
    # Remove noisy bands/select bands if specified
    if ds_config.get('remove_noisy_bands', False) and 'keep_band_ranges' in ds_config:
        keep_indices = []
        for start, end in ds_config['keep_band_ranges']:
            # Convert 1-indexed to 0-indexed
            keep_indices.extend(range(start - 1, end))
        data = data[:, :, keep_indices]
        
    # If Salinas, we need to convert classification labels to binary anomaly mask
    if dataset_name == 'salinas':
        anomaly_class = ds_config.get('anomaly_class', 15)
        # 1 for anomaly, 0 for background
        binary_gt = np.zeros_like(gt)
        binary_gt[gt == anomaly_class] = 1
        gt = binary_gt
        
    # Normalize each spectral band independently to range [0, 1]
    H, W, C = data.shape
    for b in range(C):
        band = data[:, :, b]
        b_min = band.min()
        b_max = band.max()
        if b_max > b_min:
            data[:, :, b] = (band - b_min) / (b_max - b_min)
        else:
            data[:, :, b] = np.zeros_like(band)
            
    return data, gt
