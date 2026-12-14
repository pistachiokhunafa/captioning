"""ResNet encoder: image (B,3,H,W) -> grid features (B,196,2048) (PROJECT_SPEC.md §4.1, TECHNIQUES #22-26)."""
from __future__ import annotations

import torch
from torch import nn

# children of torchvision's ResNet after dropping avgpool/fc: conv1 bn1 relu maxpool layer1..layer4
BLOCKS = {"layer1": 4, "layer2": 5, "layer3": 6, "layer4": 7}


class Encoder(nn.Module):
    """torchvision ResNet without avgpool/fc -> AdaptiveAvgPool2d(14,14) -> (B,196,2048).

    arch: resnet101 (default) or resnet50. Frozen by default; finetune_layer4=True unfreezes layer4 only;
    set_trainable([...]) unfreezes more blocks later (gradual unfreezing); train_all=True makes every weight
    trainable (random-init "no transfer" runs). pretrained=False builds random weights.
    """

    def __init__(self, pretrained: bool = True, finetune_layer4: bool = False, grid: int = 14,
                 arch: str = "resnet101", train_all: bool = False):
        super().__init__()
        from torchvision import models
        weights = {"resnet101": models.ResNet101_Weights.IMAGENET1K_V2,
                   "resnet50": models.ResNet50_Weights.IMAGENET1K_V2}
        if arch not in weights:
            raise ValueError(f"arch must be one of {sorted(weights)}")
        resnet = getattr(models, arch)(weights=weights[arch] if pretrained else None)
        self.arch, self.train_all = arch, train_all
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])  # drop avgpool and fc
        self.pool = nn.AdaptiveAvgPool2d((grid, grid))
        self.out_dim = 2048
        for p in self.backbone.parameters():
            p.requires_grad = train_all
        if finetune_layer4:
            self.set_trainable(["layer4"])

    def set_trainable(self, blocks: list[str]) -> list[nn.Parameter]:
        """Unfreeze the named blocks; returns the parameters that became trainable."""
        new = []
        for name in blocks:
            for p in self.backbone[BLOCKS[name]].parameters():
                if not p.requires_grad:
                    p.requires_grad = True
                    new.append(p)
        return new

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.backbone(images)                  # (B,2048,H/32,W/32): 8x8 for 256x256 input
        if x.device.type == "mps" and x.shape[-1] % self.pool.output_size[-1] and self.pool.output_size[-1] % x.shape[-1]:
            x = self.pool(x.cpu()).to(images.device)   # MPS can't pool non-divisible sizes (e.g. 8 -> 14)
        else:
            x = self.pool(x)                       # (B,2048,14,14)
        return x.flatten(2).transpose(1, 2)        # (B,196,2048)
