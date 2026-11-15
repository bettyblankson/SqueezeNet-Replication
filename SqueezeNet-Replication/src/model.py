import os
import torch
import torch.nn as nn


class FireModule(nn.Module):
    def __init__(self, in_channels: int, s1x1: int, e1x1: int, e3x3: int, bypass: bool = False):
        super().__init__()
        self.squeeze = nn.Conv2d(in_channels, s1x1, kernel_size=1)
        self.squeeze_act = nn.ReLU(inplace=True)
        self.expand1x1 = nn.Conv2d(s1x1, e1x1, kernel_size=1)
        self.expand3x3 = nn.Conv2d(s1x1, e3x3, kernel_size=3, padding=1)
        self.expand_act = nn.ReLU(inplace=True)
        self.use_bypass = bypass and (in_channels == (e1x1 + e3x3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.squeeze_act(self.squeeze(x))
        out = torch.cat([self.expand1x1(x), self.expand3x3(x)], dim=1)
        out = self.expand_act(out)
        if self.use_bypass:
            out = out + identity
        return out


class SqueezeNetReplication(nn.Module):
    def __init__(self, num_classes: int = 10, bypass: bool = False, dropout_p: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 96, kernel_size=7, stride=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
            FireModule(96, 16, 64, 64, bypass=False),
            FireModule(128, 16, 64, 64, bypass=bypass),
            FireModule(128, 32, 128, 128, bypass=False),
            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
            FireModule(256, 32, 128, 128, bypass=bypass),
            FireModule(256, 48, 192, 192, bypass=False),
            FireModule(384, 48, 192, 192, bypass=bypass),
            FireModule(384, 64, 256, 256, bypass=False),
            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
            FireModule(512, 64, 256, 256, bypass=bypass),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Conv2d(512, num_classes, kernel_size=1),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_uniform_(module.weight, a=0.0, mode="fan_in", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return torch.flatten(x, 1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(model: nn.Module, tmp_path: str = "tmp_model.pt") -> float:
    torch.save(model.state_dict(), tmp_path)
    size = os.path.getsize(tmp_path) / (1024 ** 2)
    os.remove(tmp_path)
    return size
