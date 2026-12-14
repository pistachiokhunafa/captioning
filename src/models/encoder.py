"""ResNet-101 encoder: image (B,3,256,256) -> grid features (B,196,2048) (PROJECT_SPEC.md §4.1)."""
from __future__ import annotations

import torch
from torch import nn


class Encoder(nn.Module):
    """torchvision ResNet-101 without avgpool/fc -> AdaptiveAvgPool2d(14,14) -> (B,196,2048).

    Frozen by default. finetune_layer4=True unfreezes layer4 only (it gets its own LR in training).
    pretrained=False builds random weights (tests only: no download).
    """

    def __init__(self, pretrained: bool = True, finetune_layer4: bool = False, grid: int = 14):
        super().__init__()
        from torchvision.models import ResNet101_Weights, resnet101
        resnet = resnet101(weights=ResNet101_Weights.IMAGENET1K_V2 if pretrained else None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])  # drop avgpool and fc
        self.pool = nn.AdaptiveAvgPool2d((grid, grid))
        self.out_dim = 2048
        for p in self.backbone.parameters():
            p.requires_grad = False
        if finetune_layer4:
            for p in self.backbone[7].parameters():  # children: conv1 bn1 relu maxpool layer1..layer4
                p.requires_grad = True

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.backbone(images)                  # (B,2048,H/32,W/32): 8x8 for 256x256 input
        if x.device.type == "mps" and x.shape[-1] % self.pool.output_size[-1] and self.pool.output_size[-1] % x.shape[-1]:
            x = self.pool(x.cpu()).to(images.device)   # MPS can't pool non-divisible sizes (e.g. 8 -> 14)
        else:
            x = self.pool(x)                       # (B,2048,14,14)
        return x.flatten(2).transpose(1, 2)        # (B,196,2048)
