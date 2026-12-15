import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class LIFSNN(nn.Module):
    """
    1. Basic Leaky Integrate-and-Fire (LIF) Spiking Neural Network.
    Flattens incoming event frames and passes them through fully connected LIF layers
    with a fixed membrane decay constant (beta).
    """

    def __init__(self, img_size=64, num_classes=2, beta=0.9):
        super().__init__()
        spike_grad = surrogate.fast_sigmoid(slope=25)
        in_features = 2 * img_size * img_size

        self.fc1 = nn.Linear(in_features, 256)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.fc2 = nn.Linear(256, 128)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.fc3 = nn.Linear(128, num_classes)
        self.lif3 = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def forward(self, x):
        # x shape: [Batch, TimeSteps, Channels=2, H, W]
        batch_size, num_steps = x.size(0), x.size(1)
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()

        spk_out_rec = []
        mem_out_rec = []

        for t in range(num_steps):
            xt = x[:, t].view(batch_size, -1)
            spk1, mem1 = self.lif1(self.fc1(xt), mem1)
            spk2, mem2 = self.lif2(self.fc2(spk1), mem2)
            spk3, mem3 = self.lif3(self.fc3(spk2), mem3)

            spk_out_rec.append(spk3)
            mem_out_rec.append(mem3)

        # Return stacked spikes and membrane potentials [TimeSteps, Batch, Classes]
        return torch.stack(spk_out_rec, dim=0), torch.stack(mem_out_rec, dim=0)
