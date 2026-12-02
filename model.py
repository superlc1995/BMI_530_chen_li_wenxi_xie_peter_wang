"""ResNet18 encoder + light U-Net decoder; outputs logits for five classes."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

# Two convolution + batch-normalization + ReLU layers refine image features.
class ConvBlock(nn.Sequential):
    def __init__(self, inp, out):
        super().__init__(
            nn.Conv2d(inp, out, 3, padding=1, bias=False),
            nn.BatchNorm2d(out), nn.ReLU(inplace=True),
            nn.Conv2d(out, out, 3, padding=1, bias=False),
            nn.BatchNorm2d(out), nn.ReLU(inplace=True),
        )

# Decoder unit: resize low-resolution features, concatenate encoder skip features, refine.
class UpBlock(nn.Module):
    def __init__(self, inp, skip_channels, out):
        super().__init__()
        self.block = ConvBlock(inp + skip_channels, out)

    def forward(self, x, skip):
        # Match the spatial size of the skip connection before concatenation.
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))

# Encoder-decoder semantic segmentation model; each output channel is a tissue class.
class ResNet18UNet(nn.Module):
    def __init__(self, num_classes=5, imagenet_pretrained=False):
        super().__init__()
        # Use the legacy pretrained= API so older torchvision versions remain supported.
        backbone = resnet18(pretrained=imagenet_pretrained)
        # ResNet18 stem and four encoder stages progressively downsample the input.
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.pool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        # Reverse the encoder path using skip connections to recover spatial detail.
        self.up4 = UpBlock(512, 256, 256)
        self.up3 = UpBlock(256, 128, 128)
        self.up2 = UpBlock(128, 64, 64)
        self.up1 = UpBlock(64, 64, 64)
        self.final = ConvBlock(64, 32)
        # A 1x1 convolution maps decoder features to one logit per tissue class.
        self.head = nn.Conv2d(32, num_classes, 1)

    def forward(self, x):
        # Remember the original H x W so the predicted mask matches the image.
        input_size = x.shape[-2:]
        # Encode: early maps keep texture detail; later maps capture broader context.
        x0 = self.stem(x)
        x1 = self.layer1(self.pool(x0))
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        # Decode: merge coarse semantic features with higher-resolution encoder maps.
        z = self.up4(x4, x3)
        z = self.up3(z, x2)
        z = self.up2(z, x1)
        z = self.up1(z, x0)
        # Restore the exact input resolution, including non-standard patch dimensions.
        z = F.interpolate(z, size=input_size, mode='bilinear', align_corners=False)
        # Return raw per-class logits; softmax is unnecessary for CrossEntropyLoss.
        return self.head(self.final(z))
