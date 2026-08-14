import argparse
import yaml
import torch
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from preprocessing.preprocess import load_hsi_data
from dataloaders.dataloader import get_train_val_loaders
from models.model import HSITransformerAD
from losses.loss import HSITotalLoss
from trainer.trainer import train_model
from inference.inference import run_full_inference
from evaluation.metrics import compute_metrics

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main():
    parser = argparse.ArgumentParser(description="Hyperspectral Anomaly Detection (v2) Trainer")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file")
    parser.add_argument("--dataset", type=str, default=None, help="Override dataset from config")
    parser.add_argument("--stage", type=int, default=4, choices=[1, 2, 3, 4], help="Ablation stage to train (1-4)")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    args = parser.parse_args()
    
    # 1. Load Configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    if args.dataset:
        config['dataset_name'] = args.dataset
    if args.epochs:
        config['training']['epochs'] = args.epochs
        
    dataset_name = config['dataset_name']
    set_seed(config['training']['seed'])
    
    print(f"\n=======================================================")
    print(f"Starting HAD Model Training - Stage {args.stage}")
    print(f"Dataset: {dataset_name.upper()} | Path Mode: {config['path_mode']}")
    print(f"=======================================================")
    
    # 2. Preprocess Data
    data, gt = load_hsi_data(config, dataset_name)
    print(f"Data shape after preprocessing: {data.shape} | Ground Truth shape: {gt.shape}")
    print(f"Anomaly pixels count: {np.sum(gt == 1)} / {gt.size} ({np.mean(gt == 1)*100:.3f}%)")
    
    # 3. Create Dataloaders
    train_loader, val_loader = get_train_val_loaders(data, config)
    
    # 4. Device and Model Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    in_channels = data.shape[2]
    model = HSITransformerAD(in_channels=in_channels, config=config, stage=args.stage).to(device)
    
    # Print parameter count
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Initialized Stage {args.stage} model with {params:,} trainable parameters.")
    
    # 5. Loss Function
    entropy_weight = config['mitigation']['entropy_loss_weight'] if config['mitigation']['use_memory_bottleneck'] else 0.0
    loss_fn = HSITotalLoss(entropy_weight=entropy_weight)
    
    # 6. Train Model
    save_dir = f"checkpoints_{dataset_name}_stage{args.stage}"
    model = train_model(
        model=model, 
        train_loader=train_loader, 
        val_loader=val_loader, 
        loss_fn=loss_fn, 
        config=config, 
        device=device,
        save_dir=save_dir
    )
    
    # 7. Run Full Inference
    print("\nRunning full image inference to generate anomaly maps...")
    inf_outputs = run_full_inference(model, data, config, device)
    
    # 8. Evaluate Metrics
    scores = inf_outputs['anomaly_score_map']
    metrics = compute_metrics(gt, scores)
    
    print("\n---------------- RESULTS SUMMARY ----------------")
    print(f"ROC AUC Score: {metrics['auc']:.4f}")
    print(f"F1 Score:      {metrics['f1']:.4f}")
    print(f"Precision:     {metrics['precision']:.4f}")
    print(f"Recall (Pd):   {metrics['recall']:.4f}")
    print(f"FAR:           {metrics['far']:.6f}")
    print(f"Best Threshold: {metrics['best_threshold']:.6f}")
    print("-------------------------------------------------")
    
    # 9. Save Results
    results_dir = f"results_{dataset_name}_stage{args.stage}"
    os.makedirs(results_dir, exist_ok=True)
    
    # Save outputs as npy
    np.save(os.path.join(results_dir, 'anomaly_score_map.npy'), scores)
    np.save(os.path.join(results_dir, 'reconstructed_cube.npy'), inf_outputs['reconstructed_cube'])
    np.save(os.path.join(results_dir, 'reconstruction_error_map.npy'), inf_outputs['reconstruction_error_map'])
    np.save(os.path.join(results_dir, 'error_attention_map.npy'), inf_outputs['error_attention_map'])
    
    # Save binary mask
    binary_mask = (scores >= metrics['best_threshold']).astype(np.uint8)
    np.save(os.path.join(results_dir, 'binary_anomaly_mask.npy'), binary_mask)
    
    # Save metrics yaml
    metrics_summary = {k: v for k, v in metrics.items() if not k.endswith('_curve')}
    with open(os.path.join(results_dir, 'metrics.yaml'), 'w') as f:
        yaml.dump(metrics_summary, f)
        
    # Generate and save plots
    plt.figure(figsize=(18, 5))
    
    plt.subplot(1, 4, 1)
    # Band 10 visualization as reference
    plt.imshow(data[:, :, min(10, data.shape[2]-1)], cmap='gray')
    plt.title("Reference Band")
    plt.axis('off')
    
    plt.subplot(1, 4, 2)
    plt.imshow(gt, cmap='jet')
    plt.title("Ground Truth Mask")
    plt.axis('off')
    
    plt.subplot(1, 4, 3)
    plt.imshow(scores, cmap='jet')
    plt.title("Anomaly Score Map")
    plt.axis('off')
    
    plt.subplot(1, 4, 4)
    # ROC Curve
    plt.plot(metrics['fpr_curve'], metrics['tpr_curve'], color='darkorange', lw=2, label=f"AUC = {metrics['auc']:.4f}")
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Alarm Rate')
    plt.ylabel('Detection Probability')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'detection_results.png'), dpi=150)
    plt.close()
    
    print(f"Results, numpy maps, metrics and plots saved to '{results_dir}/'")

if __name__ == "__main__":
    main()
