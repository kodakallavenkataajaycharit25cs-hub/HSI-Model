import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import os
import numpy as np

def train_model(model, train_loader, val_loader, loss_fn, config, device, save_dir='checkpoints'):
    os.makedirs(save_dir, exist_ok=True)
    
    # Optimizer & Scheduler
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=config['training']['lr'], 
        weight_decay=config['training']['weight_decay']
    )
    
    epochs = config['training']['epochs']
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    patience = config['training']['early_stopping_patience']
    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_checkpoint_path = os.path.join(save_dir, 'best_model.pth')
    
    for epoch in range(1, epochs + 1):
        # 1. Training Phase
        model.train()
        train_loss = 0.0
        train_rec_loss = 0.0
        train_entropy_loss = 0.0
        
        for patches, _ in train_loader:
            patches = patches.to(device)
            
            optimizer.zero_grad()
            outputs = model(patches, training=True)
            
            # Compute loss
            losses = loss_fn(patches, outputs)
            loss = losses['loss']
            
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item() * patches.size(0)
            train_rec_loss += losses['rec_loss'].item() * patches.size(0)
            train_entropy_loss += losses['entropy_loss'].item() * patches.size(0)
            
        train_loss /= len(train_loader.dataset)
        train_rec_loss /= len(train_loader.dataset)
        train_entropy_loss /= len(train_loader.dataset)
        
        # 2. Validation Phase (contiguously held-out spatial block)
        model.eval()
        val_loss = 0.0
        val_rec_loss = 0.0
        val_entropy_loss = 0.0
        
        with torch.no_grad():
            for patches, _ in val_loader:
                patches = patches.to(device)
                outputs = model(patches, training=False)
                
                losses = loss_fn(patches, outputs)
                loss = losses['loss']
                
                val_loss += loss.item() * patches.size(0)
                val_rec_loss += losses['rec_loss'].item() * patches.size(0)
                val_entropy_loss += losses['entropy_loss'].item() * patches.size(0)
                
        val_loss /= len(val_loader.dataset)
        val_rec_loss /= len(val_loader.dataset)
        val_entropy_loss /= len(val_loader.dataset)
        
        # Step LR scheduler
        scheduler.step()
        
        print(f"Epoch {epoch:03d}/{epochs} | "
              f"Train Loss: {train_loss:.6f} (Rec: {train_rec_loss:.6f}, Ent: {train_entropy_loss:.6f}) | "
              f"Val Loss: {val_loss:.6f} (Rec: {val_rec_loss:.6f}, Ent: {val_entropy_loss:.6f})")
        
        # Checkpoint saving & Early Stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            
            # Save best checkpoint
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_loss': val_loss,
                'config': config
            }, best_checkpoint_path)
            # print("  Saved new best checkpoint.")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered after {epoch} epochs of no improvement.")
                break
                
    # Load the best state for evaluation
    if os.path.exists(best_checkpoint_path):
        checkpoint = torch.load(best_checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded best model from epoch {checkpoint['epoch']} with Val Loss: {checkpoint['val_loss']:.6f}")
        
    return model
