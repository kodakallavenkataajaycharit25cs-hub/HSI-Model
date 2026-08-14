import subprocess
import yaml
import os

def run_experiment(stage, epochs=1):
    print(f"\n=======================================================")
    print(f"RUNNING ABLATION: STAGE {stage} FOR {epochs} EPOCHS")
    print(f"=======================================================")
    cmd = [
        "python", "-u", "train.py",
        "--stage", str(stage),
        "--epochs", str(epochs)
    ]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        # Parse output for AUC
        auc = None
        for line in result.stdout.split("\n"):
            if "ROC AUC Score:" in line:
                auc = float(line.split(":")[-1].strip())
            # Print important progress output
            if "Epoch" in line or "ROC AUC Score" in line or "FAR" in line:
                print("  ", line.strip())
        return auc
    except subprocess.CalledProcessError as e:
        print(f"Error running Stage {stage}: {e}")
        return None

def main():
    stages = [1, 2, 3, 4]
    epochs = 1
    results = {}
    
    for stage in stages:
        auc = run_experiment(stage, epochs=epochs)
        if auc is not None:
            results[stage] = auc
            
    print("\n=======================================================")
    print("Ablation Study Run Finished.")
    print("Summary:")
    for stage, auc in results.items():
        print(f"Stage {stage} (ROC AUC): {auc:.4f}")
    print("=======================================================")
    
    with open("ablation_summary.yaml", "w") as f:
        yaml.dump(results, f)

if __name__ == "__main__":
    main()
