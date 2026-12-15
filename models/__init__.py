from .lif_snn import LIFSNN
from .conv_snn import ConvSNN
from .plif_snn import PLIFSNN
from .alif_lsnn import ALIFLSNN
from .spiking_resnet import SpikingResNet


MODEL_REGISTRY = {
    "LIF-SNN": LIFSNN,
    "ConvSNN": ConvSNN,
    "PLIF-SNN": PLIFSNN,
    "ALIF/LSNN": ALIFLSNN,
    "Spiking ResNet": SpikingResNet,
}


def get_model(name, img_size=64, num_classes=2):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name](img_size=img_size, num_classes=num_classes)
