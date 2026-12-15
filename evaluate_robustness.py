import torch
import pandas as pd
from utils.flame_dataset import build_flame_dataloaders
from utils.metrics import compute_classification_metrics
from models import MODEL_REGISTRY, get_model


def apply_perturbation(spike_batch, condition):
    """
    Simulates real-world wildfire camera degradations on event streams [B, T, 2, H, W].
    """
    x = spike_batch.clone()
    if condition == "Dense smoke":
        # Suppresses contrast -> drops 30% of true spikes
        mask = (torch.rand_like(x) > 0.30).float()
        return x * mask
    elif condition == "Low illumination":
        # Drops 40% of events + adds dark-current shot noise
        mask = (torch.rand_like(x) > 0.40).float()
        noise = (torch.rand_like(x) < 0.03).float()
        return torch.clamp(x * mask + noise, 0.0, 1.0)
    elif condition == "Moving vegetation":
        # Adds structured background spike clutter
        clutter = (torch.rand_like(x) < 0.05).float()
        return torch.clamp(x + clutter, 0.0, 1.0)
    elif condition == "Camera vibration":
        # Shifts spatial frames by 2 pixels across time steps
        return torch.roll(x, shifts=2, dims=-1)
    elif condition == "Flame flicker":
        # Drops intermittent single time-step bursts
        t_mask = (torch.rand((1, x.size(1), 1, 1, 1), device=x.device) > 0.15).float()
        return x * t_mask
    return x


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val_loader, _ = build_flame_dataloaders(root_dir="data/FLAME", batch_size=32)

    conditions = [
        "Dense smoke",
        "Low illumination",
        "Moving vegetation",
        "Camera vibration",
        "Flame flicker",
    ]

    records = []
    for model_name in MODEL_REGISTRY.keys():
        model = get_model(model_name, img_size=64, num_classes=2).to(device)
        safe_name = model_name.replace("/", "_").replace(" ", "_").lower()
        ckpt_path = f"checkpoints/{safe_name}_best.pt"
        try:
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
        except FileNotFoundError:
            pass
        model.eval()

        for cond in conditions:
            preds, targets = [], []
            for x, y in val_loader:
                x_pert = apply_perturbation(x.to(device), cond)
                spk_rec, _ = model(x_pert)
                preds.extend(spk_rec.sum(dim=0).argmax(dim=1).cpu().tolist())
                targets.extend(y.tolist())

            m = compute_classification_metrics(targets, preds)
            records.append({
                "Architecture": model_name,
                "Condition": cond,
                "Recall": m["Recall"],
                "Accuracy": m["Accuracy"]
            })

    df = pd.DataFrame(records)
    df.to_csv("results/robustness_evaluation.csv", index=False)
    print(df.pivot(index="Architecture", columns="Condition", values="Recall"))


if __name__ == "__main__":
    main()
