import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Two rounds of: 3x3 convolution -> batch norm -> ReLU."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SiamUNet(nn.Module):
    """Siamese U-Net with difference skip connections (FC-Siam-diff style)."""

    def __init__(self, in_ch=13, base=16):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8   # 16, 32, 64, 128

        # Encoder: shared by both dates
        self.enc1 = ConvBlock(in_ch, c1)
        self.enc2 = ConvBlock(c1, c2)
        self.enc3 = ConvBlock(c2, c3)
        self.bottleneck = ConvBlock(c3, c4)
        self.pool = nn.MaxPool2d(2)

        # Decoder: upsample, join with skip, refine
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(c3 * 2, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(c1 * 2, c1)

        self.head = nn.Conv2d(c1, 1, kernel_size=1)   # 1 score per pixel

    def encode(self, x):
        s1 = self.enc1(x)                    # (B, 16, 96, 96)
        s2 = self.enc2(self.pool(s1))        # (B, 32, 48, 48)
        s3 = self.enc3(self.pool(s2))        # (B, 64, 24, 24)
        b = self.bottleneck(self.pool(s3))   # (B, 128, 12, 12)
        return s1, s2, s3, b

    def forward(self, x):
        # x: (B, 2, 13, H, W) -> split into the two dates
        x1, x2 = x[:, 0], x[:, 1]
        a1, a2, a3, ab = self.encode(x1)     # same weights...
        b1, b2, b3, bb = self.encode(x2)     # ...used twice = Siamese

        d1, d2, d3 = (a1 - b1).abs(), (a2 - b2).abs(), (a3 - b3).abs()
        d = (ab - bb).abs()

        y = self.dec3(torch.cat([self.up3(d), d3], dim=1))   # (B, 64, 24, 24)
        y = self.dec2(torch.cat([self.up2(y), d2], dim=1))   # (B, 32, 48, 48)
        y = self.dec1(torch.cat([self.up1(y), d1], dim=1))   # (B, 16, 96, 96)
        return self.head(y)                                  # (B, 1, 96, 96)