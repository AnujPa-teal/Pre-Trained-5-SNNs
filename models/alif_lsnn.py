import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class AdaptiveLIFCell(nn.Module):
    """
    Custom Adaptive LIF (ALIF) neuron layer: firing threshold dynamically increases
    after each spike and decays back slowly, providing short-term temporal memory
    (LSNN behavior) to filter repetitive wind/vegetation motion.
    """

    def __init__(self, features, beta=0.9, rho=0.95, thresh_inc=0.25):
        super().__init__()
        self.beta = beta
        self.rho = rho
        self.thresh_inc = thresh_inc
        self.spike_fn = surrogate.fast_sigmoid(slope=25)

    def forward(self, inp, mem, adapt_thresh):
        mem = self.beta * mem + inp
        effective_thresh = 1.0 + adapt_thresh
        spk = self.spike_fn(mem - effective_thresh)
        # Soft reset + adaptive threshold boost
        mem = mem - spk * effective_thresh
        adapt_thresh = self.rho * adapt_thresh + self.thresh_inc * spk
        return spk, mem, adapt_thresh


class ALIFLSNN(nn.Module):
    """
    4. Adaptive LIF / Long Short-Term Memory SNN (ALIF/LSNN).
    Combines spatial spiking convolutions with recurrent adaptive-threshold neurons.
    """

    def __init__(self, img_size=64, num_classes=2):
        super().__init__()
        spike_grad = surrogate.fast_sigmoid(slope=25)

        self.conv1 = nn.Conv2d(2, 16, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2)
        self.lif1 = snn.Leaky(beta=0.9, spike_grad=spike_grad)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2)
        self.lif2 = snn.Leaky(beta=0.9, spike_grad=spike_grad)

        flat_dim = 32 * (img_size // 4) * (img_size // 4)
        self.fc_in = nn.Linear(flat_dim, 160)
        self.fc_rec = nn.Linear(160, 160, bias=False)
        self.alif = AdaptiveLIFCell(160)

        self.fc_out = nn.Linear(160, num_classes)
        self.lif_out = snn.Leaky(beta=0.9, spike_grad=spike_grad)

    def forward(self, x):
        batch_size, num_steps = x.size(0), x.size(1)
        device = x.device

        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem_alif = torch.zeros((batch_size, 160), device=device)
        adapt_thresh = torch.zeros((batch_size, 160), device=device)
        spk_alif = torch.zeros((batch_size, 160), device=device)
        mem_out = self.lif_out.init_leaky()

        spk_out_rec, mem_out_rec = [], []

        for t in range(num_steps):
            xt = x[:, t]
            spk1, mem1 = self.lif1(self.pool1(self.conv1(xt)), mem1)
            spk2, mem2 = self.lif2(self.pool2(self.conv2(spk1)), mem2)
            flat = spk2.view(batch_size, -1)

            rec_input = self.fc_in(flat) + self.fc_rec(spk_alif)
            spk_alif, mem_alif, adapt_thresh = self.alif(rec_input, mem_alif, adapt_thresh)

            spk_out, mem_out = self.lif_out(self.fc_out(spk_alif), mem_out)
            spk_out_rec.append(spk_out)
            mem_out_rec.append(mem_out)

        return torch.stack(spk_out_rec, dim=0), torch.stack(mem_out_rec, dim=0)
