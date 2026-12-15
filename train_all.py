import os
import time
import pandas as pd
import torch
import torch.nn as nn
import snntorch.functional as SF

from utils.flame_dataset import build_flame_dataloaders
from utils.metrics import compute_classification_metrics, count_parameters_and_size
from models import MODEL_REGISTRY, get_model


def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0.0

    for spike_data, targets in loader:
        spike_data, targets = spike_data.to(device), targets.to(device)

        optimizer.zero_grad()
        # Forward pass over T time steps -> spk_rec: [T, B, num_classes]
        spk_rec, mem_rec = model(spike_data)

        # Cross-entropy applied to spike counts across time steps
        loss = loss_fn(spk_rec, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_targets = [], []

    for spike_data, targets in loader:
        spike_data = spike_data.to(device)
        spk_rec, _ = model(spike_data)

        # Predict class with the highest total spike count over T time steps
        spike_counts = spk_rec.sum(dim=0)
        preds = spike_counts.argmax(dim=1).cpu().tolist()

        all_preds.extend(preds)
        all_targets.extend(targets.tolist())

    return compute_classification_metrics(all_targets, all_preds)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running SNN Wildfire Training Pipeline on device: {device}")

    # Hyperparameters
    IMG_SIZE = 64
    NUM_STEPS = 10
    BATCH_SIZE = 32
    EPOCHS = 15
    LR = 1e-3

    train_loader, val_loader, is_synthetic = build_flame_dataloaders(
        root_dir="data/FLAME",
        batch_size=BATCH_SIZE,
        num_steps=NUM_STEPS,
        img_size=IMG_SIZE
    )

    if is_synthetic:
        print("[INFO] data/FLAME/ is empty -> using synthetic event fallback so script runs out-of-the-box.")
    else:
        print("[INFO] Loaded real FLAME wildfire dataset from data/FLAME/.")

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # Spike-rate Cross-Entropy Loss from snnTorch
    loss_fn = SF.ce_count_loss()
    summary_rows = []

    for model_name in MODEL_REGISTRY.keys():
        print(f"\n{'='*60}\nTraining Architecture: {model_name}\n{'='*60}")
        model = get_model(model_name, img_size=IMG_SIZE, num_classes=2).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

        params_m, size_mb = count_parameters_and_size(model)
        best_f1 = -1.0
        best_metrics = {}
        start_time = time.time()

        for epoch in range(1, EPOCHS + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
            metrics = evaluate(model, val_loader, device)
            scheduler.step()

            if metrics["F1"] > best_f1:
                best_f1 = metrics["F1"]
                best_metrics = metrics
                safe_name = model_name.replace("/", "_").replace(" ", "_").lower()
                torch.save(model.state_dict(), f"checkpoints/{safe_name}_best.pt")

            print(
                f"Epoch [{epoch:02d}/{EPOCHS:02d}] | Loss: {train_loss:.4f} | "
                f"Acc: {metrics['Accuracy']:.2f}% | F1: {metrics['F1']:.2f}% | "
                f"FNR: {metrics['FNR']:.2f}%"
            )

        elapsed = round(time.time() - start_time, 2)
        summary_rows.append({
            "Architecture": model_name,
            **best_metrics,
            "Parameters_M": params_m,
            "Model_Size_MB": size_mb,
            "Train_Time_sec": elapsed
        })

    results_df = pd.DataFrame(summary_rows)
    results_df.to_csv("results/training_summary.csv", index=False)
    print("\nAll 5 SNN models trained successfully! Summary saved to results/training_summary.csv:")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
