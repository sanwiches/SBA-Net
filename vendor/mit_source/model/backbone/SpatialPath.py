import torch
import torch.nn as nn


class ConvBNReLU(nn.Sequential):
    """
    Basic convolution block:
    Conv2d -> BatchNorm2d -> ReLU
    """

    def __init__(self, in_channels, out_channels,
                 kernel_size=3, stride=1):

        padding = kernel_size // 2

        super(ConvBNReLU, self).__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )


class SpatialPath(nn.Module):
    """
    Shallow spatial feature extraction branch.

    Input:
        x: [B, 3, H, W]

    Outputs:
        x0: [B, 64, H, W]
        x1: [B, 128, H/2, W/2]
    """

    def __init__(self):
        super(SpatialPath, self).__init__()

        # Full-resolution spatial feature
        self.conv1 = ConvBNReLU(
            in_channels=3,
            out_channels=64,
            kernel_size=3,
            stride=1
        )

        # Half-resolution spatial feature
        self.conv2 = ConvBNReLU(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            stride=2
        )

    def forward(self, x):

        x0 = self.conv1(x)
        x1 = self.conv2(x0)

        return x0, x1


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = SpatialPath().to(device)

    print("Device:", device)

    for size in [352, 176]:

        x = torch.randn(
            2, 3, size, size,
            device=device
        )

        x0, x1 = model(x)

        print("\nInput:", tuple(x.shape))
        print("x0:", tuple(x0.shape))
        print("x1:", tuple(x1.shape))

        assert x0.shape == (2, 64, size, size)

        assert x1.shape == (
            2, 128, size // 2, size // 2
        )

    # Gradient verification
    model.train()

    x = torch.randn(
        2, 3, 352, 352,
        device=device,
        requires_grad=True
    )

    x0, x1 = model(x)

    loss = x0.mean() + x1.mean()
    loss.backward()

    print("\nGradient verification: PASS")
    print("SpatialPath verification: PASS")
