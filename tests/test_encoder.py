import torch

from src.models.encoder import Encoder


def test_output_shape():
    enc = Encoder(pretrained=False).eval()
    with torch.no_grad():
        out = enc(torch.randn(2, 3, 256, 256))
    assert out.shape == (2, 196, 2048)


def test_frozen_by_default_gets_no_grad():
    enc = Encoder(pretrained=False)
    assert not any(p.requires_grad for p in enc.parameters())
    x = torch.randn(1, 3, 64, 64, requires_grad=True)
    enc(x).sum().backward()
    assert all(p.grad is None for p in enc.parameters())


def test_finetune_layer4_only():
    enc = Encoder(pretrained=False, finetune_layer4=True)
    trainable = {n.split(".")[1] for n, p in enc.named_parameters() if p.requires_grad}
    assert trainable == {"7"}                       # backbone[7] is layer4
    assert any(p.requires_grad for p in enc.backbone[7].parameters())
    assert not any(p.requires_grad for p in enc.backbone[4].parameters())  # layer1 stays frozen
