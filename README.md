# Neuromorphic Wildfire Detection — SNN Training Repository

A modular PyTorch + `snnTorch` repository for training and evaluating five Spiking Neural Network (SNN) architectures on the **FLAME** (Fire Luminosity Airborne-based Machine learning Evaluation) dataset converted into temporal event/spike frames.

## Project Structure

```text
neuromorphic_wildfire_snn/
├── data/
│   └── FLAME/                  # Place FLAME dataset folders here (Fire/ and No_Fire/)
├── models/
│   ├── __init__.py             # Model factory registry
│   ├── lif_snn.py              # 1. Basic Leaky Integrate-and-Fire SNN
│   ├── conv_snn.py             # 2. Convolutional SNN
│   ├── plif_snn.py             # 3. Parametric LIF SNN (learnable decay beta)
│   ├── alif_lsnn.py            # 4. Adaptive LIF / Long Short-Term Memory SNN
│   └── spiking_resnet.py       # 5. Deep Spiking ResNet with surrogate skip connections
├── utils/
│   ├── __init__.py
│   ├── flame_dataset.py        # FLAME loader + RGB-to-Event temporal difference encoder
│   └── metrics.py              # Accuracy, Precision, Recall, F1, FNR & spike-rate profiler
├── train_all.py                # Sequential training pipeline for all 5 SNN architectures
├── evaluate_robustness.py      # Robustness testing (smoke, low-light, flicker, jitter)
└── requirements.txt            # Dependencies (torch, snntorch, torchvision, etc.)
```

## How It Works

1. **Event-Stream Encoding (`utils/flame_dataset.py`):**
   * Loads FLAME RGB imagery (`Fire` vs `No_Fire`).
   * Simulates temporal event-camera frames (`T` time steps) via frame-to-frame logarithmic brightness differences (`ON` and `OFF` polarity channels) combined with rate/delta spike encoding.
2. **Surrogate Gradient Backpropagation (`train_all.py`):**
   * Because biological spikes (`0` or `1`) have zero derivative almost everywhere, `snnTorch` uses **surrogate gradients** (`fast_sigmoid`) during the backward pass so standard AdamW + Backpropagation Through Time (BPTT) can train the network.
3. **Sequential Model Training (`train_all.py`):**
   * Iterates through `LIF-SNN`, `ConvSNN`, `PLIF-SNN`, `ALIF/LSNN`, and `Spiking ResNet`, logs validation metrics, saves best weights to `checkpoints/`, and exports a summary CSV to `results/training_summary.csv`.
