import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class L2Norm(nn.Module):
    """L2-normalize embeddings so cosine search can use a dot product."""

    def forward(self, x):
        return F.normalize(x, p=2, dim=1)


class FontNet(nn.Module):
    def __init__(self,
                 arch="resnet18",
                 embed_dim=128,
                 pretrained=True,
                 small_input=True,
                 dropout=0.1):
        """
        Args:
            arch: Backbone name: resnet18, resnet34, or mobilenet_v3_small.
            embed_dim: Output embedding dimension.
            pretrained: Whether to load torchvision pretrained weights.
            small_input: Use a smaller first convolution for 64x64 glyph images.
            dropout: Dropout rate before the projection layer.
        """
        super(FontNet, self).__init__()
        self.arch = arch
        self.small_input = small_input

        self.backbone, num_features = self._build_backbone(arch, pretrained)

        if self.small_input and "resnet" in arch:
            self.backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            self.backbone.maxpool = nn.Identity()

        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(num_features, embed_dim),
            nn.BatchNorm1d(embed_dim),
            L2Norm(),
        )

    def _build_backbone(self, arch, pretrained):
        """Build a torchvision backbone and remove its classification head."""
        if arch == "resnet18":
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            num_features = model.fc.in_features
            model.fc = nn.Identity()
        elif arch == "resnet34":
            model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT if pretrained else None)
            num_features = model.fc.in_features
            model.fc = nn.Identity()
        elif arch == "mobilenet_v3_small":
            model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
            num_features = model.classifier[0].in_features
            model.classifier = nn.Identity()
        else:
            raise ValueError(f"Unsupported architecture: {arch}")

        return model, num_features

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch, 3, height, width).
        Returns:
            L2-normalized embedding tensor of shape (batch, embed_dim).
        """
        features = self.backbone(x)
        if len(features.shape) > 2:
            features = torch.flatten(features, 1)
        return self.head(features)


def build_model(args):
    """Build a FontNet model from an argparse namespace or similar object."""
    arch = getattr(args, "arch", "resnet18")
    embed_dim = getattr(args, "embed_dim", 128)
    pretrained = getattr(args, "pretrained", False)

    print(f"Building Model: {arch} | Embedding Dim: {embed_dim} | Pretrained: {pretrained} | Small Input Mode: True")

    return FontNet(
        arch=arch,
        embed_dim=embed_dim,
        pretrained=pretrained,
        small_input=True,
    )


if __name__ == "__main__":
    print("Testing FontNet Model...")
    dummy_input = torch.randn(2, 3, 64, 64)

    model_r18 = FontNet(arch="resnet18", embed_dim=128, pretrained=False)
    output = model_r18(dummy_input)
    print(f"ResNet18 Output shape: {output.shape}")
    print(f"Norm check: {output[0].norm().item():.4f}")

    model_mb = FontNet(arch="mobilenet_v3_small", embed_dim=128, pretrained=False)
    output_mb = model_mb(dummy_input)
    print(f"MobileNet Output shape: {output_mb.shape}")
