import os
import glob
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as T


class FLAMEEventDataset(Dataset):
    """
    Loads FLAME wildfire dataset images (or video frames) and encodes them into
    neuromorphic event-camera spike tensors of shape [T, C=2, H, W], where the 2
    channels represent ON (+brightness change) and OFF (-brightness change) events.
    """

    def __init__(self, root_dir, num_steps=10, img_size=64, threshold=0.12, synthetic_fallback=True):
        self.root_dir = root_dir
        self.num_steps = num_steps
        self.img_size = img_size
        self.threshold = threshold
        self.samples = []

        # Expected FLAME directory layout:
        # data/FLAME/Fire/*.jpg and data/FLAME/No_Fire/*.jpg
        for label, class_name in enumerate(["No_Fire", "Fire"]):
            class_path = os.path.join(root_dir, class_name)
            if os.path.isdir(class_path):
                for ext in ("*.jpg", "*.jpeg", "*.png"):
                    for filepath in glob.glob(os.path.join(class_path, ext)):
                        self.samples.append((filepath, label))

        self.use_synthetic = len(self.samples) == 0 and synthetic_fallback
        if self.use_synthetic:
            # Allows dry-running the pipeline before downloading the 12GB FLAME dataset
            self.num_synthetic = 400

        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.Grayscale(num_output_channels=1),
            T.ToTensor(),
        ])

    def __len__(self):
        return self.num_synthetic if self.use_synthetic else len(self.samples)

    def _encode_to_event_stream(self, base_frame):
        """
        Converts a single frame [1, H, W] into [T, 2, H, W] event spikes by simulating
        micro-saccades / flame flicker brightness changes across T time steps.
        """
        events = torch.zeros((self.num_steps, 2, self.img_size, self.img_size))
        prev_log = torch.log(base_frame + 1e-3)

        for t in range(self.num_steps):
            # Simulate temporal intensity fluctuation (e.g., flame flicker / sensor motion)
            shift_x = int(np.sin(t * 0.7) * 2)
            shifted = torch.roll(base_frame, shifts=shift_x, dims=-1)
            jitter = torch.randn_like(shifted) * 0.03
            curr_log = torch.log(torch.clamp(shifted + jitter, 0.0, 1.0) + 1e-3)

            diff = curr_log - prev_log
            events[t, 0] = (diff > self.threshold).float().squeeze(0)   # ON spikes
            events[t, 1] = (diff < -self.threshold).float().squeeze(0)  # OFF spikes
            prev_log = curr_log

        return events

    def __getitem__(self, idx):
        if self.use_synthetic:
            label = idx % 2
            img = torch.rand((1, self.img_size, self.img_size)) * 0.3
            if label == 1:
                # Inject localized high-intensity flame core
                cx, cy = self.img_size // 2, self.img_size // 2
                img[:, cx - 8:cx + 8, cy - 8:cy + 8] += 0.65
            spike_train = self._encode_to_event_stream(img)
            return spike_train, torch.tensor(label, dtype=torch.long)

        filepath, label = self.samples[idx]
        image = Image.open(filepath).convert("RGB")
        tensor_img = self.transform(image)
        spike_train = self._encode_to_event_stream(tensor_img)
        return spike_train, torch.tensor(label, dtype=torch.long)


def build_flame_dataloaders(root_dir="data/FLAME", batch_size=32, num_steps=10, img_size=64):
    dataset = FLAMEEventDataset(
        root_dir=root_dir,
        num_steps=num_steps,
        img_size=img_size,
        synthetic_fallback=True
    )
    train_len = int(0.8 * len(dataset))
    val_len = len(dataset) - train_len
    train_set, val_set = random_split(
        dataset, [train_len, val_len],
        generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, dataset.use_synthetic
