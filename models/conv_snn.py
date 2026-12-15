import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class ConvSNN(nn.Module):
    """
    2. Convolutional Spiking Neural Network (ConvSNN).
    Extracts spatial flame/smoke edges with 2D convolutions before integrating
    spikes over time.
    """

    def __init__(self, img_size=64, num_classes=2, beta=0.9):
        super().__init__()
        spike_grad = surrogate.fast_sigmoid(slope=25)

        self.conv1 = nn.Conv2d(2, 16, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        flat_dim = 32 * (img_size // 4) * (img_size // 4)
        self.fc1 = nn.Linear(flat_dim, 128)
        self.lif3 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.fc2 = nn.Linear(128, num_classes)
        self.lif4 = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def forward(self, x):
        batch_size, num_steps = x.size(0), x.size(1)
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()
        mem4 = self.lif4.init_leaky()

        spk_out_rec, mem_out_rec = [], []

        for t in range(num_steps):
            xt = x[:, t]
            spk1, mem1 = self.lif1(self.pool1(self.conv1(xt)), mem1)
            spk2, mem2 = self.lif2(self.pool2(self.conv2(spk1)), mem2)
            flat = spk2.view(batch_size, -1)
            spk3, mem3 = self.lif3(self.fc1(flat), mem3)
            spk4, mem4 = self.lif4(self.fc2(spk3), mem4)

            spk_out_rec.append(spk4)
            mem_out_rec.append(mem4)

        return torch.stack(spk_out_rec, dim=0), torch.stack(mem_out_rec, dim=0)
