import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class SpikingResidualBlock(nn.Module):
    """
    Spiking Residual Block with spike-element-wise (SEW) identity shortcut
    to prevent vanishing spike rates in deeper architectures.
    """

    def __init__(self, channels, beta=0.9):
        super().__init__()
        spike_grad = surrogate.fast_sigmoid(slope=25)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def forward(self, x, mem1, mem2):
        spk1, mem1 = self.lif1(self.bn1(self.conv1(x)), mem1)
        spk2, mem2 = self.lif2(self.bn2(self.conv2(spk1)), mem2)
        # Residual spike addition
        out = spk2 + x
        return out, mem1, mem2


class SpikingResNet(nn.Module):
    """
    5. Deep Spiking ResNet.
    Highest capacity & robustness under dense smoke and low-light conditions.
    """

    def __init__(self, img_size=64, num_classes=2, beta=0.9):
        super().__init__()
        spike_grad = surrogate.fast_sigmoid(slope=25)

        self.stem_conv = nn.Conv2d(2, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(32)
        self.stem_lif = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.block1 = SpikingResidualBlock(32, beta=beta)
        self.down_conv = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.down_bn = nn.BatchNorm2d(64)
        self.down_lif = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.block2 = SpikingResidualBlock(64, beta=beta)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)
        self.out_lif = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def forward(self, x):
        batch_size, num_steps = x.size(0), x.size(1)

        m_stem = self.stem_lif.init_leaky()
        m1_1, m1_2 = self.block1.lif1.init_leaky(), self.block1.lif2.init_leaky()
        m_down = self.down_lif.init_leaky()
        m2_1, m2_2 = self.block2.lif1.init_leaky(), self.block2.lif2.init_leaky()
        m_out = self.out_lif.init_leaky()

        spk_out_rec, mem_out_rec = [], []

        for t in range(num_steps):
            xt = x[:, t]
            s_stem, m_stem = self.stem_lif(self.stem_bn(self.stem_conv(xt)), m_stem)
            s_b1, m1_1, m1_2 = self.block1(s_stem, m1_1, m1_2)
            s_down, m_down = self.down_lif(self.down_bn(self.down_conv(s_b1)), m_down)
            s_b2, m2_1, m2_2 = self.block2(s_down, m2_1, m2_2)

            pooled = self.avg_pool(s_b2).view(batch_size, -1)
            s_out, m_out = self.out_lif(self.fc(pooled), m_out)

            spk_out_rec.append(s_out)
            mem_out_rec.append(m_out)

        return torch.stack(spk_out_rec, dim=0), torch.stack(mem_out_rec, dim=0)
