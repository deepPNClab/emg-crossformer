import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

__all__ = ["MKCNN"]


class Conv2d_Circular8(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        pad_LRTB,
        stride=1,
        bias=True,
        device=None
    ):
        super(Conv2d_Circular8, self).__init__()

        self.conv_no_pad = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            bias=bias,
            stride=stride,
            device=device
        )
        self.pad = pad_LRTB

    def forward(self, x):
        circ_ch = x[:, :, :, 0:8]
        other_ch = x[:, :, :, 8:]
        y = nn.functional.pad(circ_ch, pad=self.pad, mode='circular')
        y = torch.cat((y, other_ch), dim=-1)
        y = self.conv_no_pad(y)
        return y


# %% Convolution to reduce parameter number
class SeparableConv2d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        depth,
        kernel_size,
        bias=False,
        device=None
    ):
        super(SeparableConv2d, self).__init__()

        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels * depth,
            kernel_size=kernel_size,
            groups=in_channels,
            padding=1,
            bias=bias,
            device=device
        )
        self.pointwise = nn.Conv2d(
            in_channels * depth,
            out_channels,
            kernel_size=1,
            bias=bias,
            device=device
        )

    def forward(self, x):
        y = self.depthwise(x)
        y = self.pointwise(y)
        return y

class MultiKernelConv2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_sizes=None):
        """
        :param in_channels:
            1 for signals
        :param out_channels:
            will be then multiplied by 2 in the
            separable conv block -> out total = 2*out_ch
        :param kernel_sizes:
            need to be an 2D array or tensor with shape (int,2) for 2d convolution,
            first dimensions sets number of parallel kernel
        """
        super(MultiKernelConv2D, self).__init__()
        if kernel_sizes is None:
            kernel_sizes = np.full((5, 2), [1, 3]).astype(int)
        for i in range(5):
            kernel_sizes[i][0] = 10 * (i + 1)
        if kernel_sizes.shape[1] != 2:
            print("Error, second dimensions must be 2 for convolution")

        self.padd_list = list()
        for j in range(kernel_sizes.shape[0]):
            if kernel_sizes[j][0] % 2 == 0:
                self.padd_list.append(
                    (int(kernel_sizes[j][0] / 2), int(kernel_sizes[j][0] / 2) - 1)
                )
            else:
                self.padd_list.append(
                    (int((kernel_sizes[j][0] - 1) / 2), int((kernel_sizes[j][0] - 1) / 2))
                )

        self.kernels = nn.ModuleList(
            nn.Sequential(
                Conv2d_Circular8(
                    in_channels, out_channels, tuple(kernel_sizes[k]),
                    pad_LRTB=(
                        round(kernel_sizes[k][1] / 2),
                        round(kernel_sizes[k][1] / 2), 
                        0, 0
                    )
                ),
                nn.BatchNorm2d(out_channels),
                nn.ZeroPad2d(
                    (0, 0, self.padd_list[k][0], self.padd_list[k][1])
                ),
                nn.ELU(alpha=1.0),
                nn.MaxPool2d((20, 1)),
                nn.Dropout2d(0.2),
                SeparableConv2d(out_channels, 2 * out_channels, 1, 3),
                nn.BatchNorm2d(2 * out_channels),
                nn.ELU(alpha=1.0),
                nn.MaxPool2d(2),
                nn.Dropout2d(0.2)
            )
            for k in range(np.shape(kernel_sizes)[0])
        )

    def forward(self, inputs):
        out = [module(inputs) for module in self.kernels] 
        return torch.cat(out, dim=1)


class MKCNN(nn.Module):
    def __init__(
        self,
        out_ch = np.array([32, 128, 128, 128]),
        in_ch=1,
        multi_kernel_sizes=None,
        kernel_dim=np.array([1, 3, 3]),
        number_of_classes=41
    ):
        super(MKCNN, self).__init__()
        if multi_kernel_sizes is not None:
            self.multi_kernel_sizes = multi_kernel_sizes
        else:
            multi_kernel_sizes = np.full((5, 2), [1, 3]).astype(int)
            for i in range(5):
                multi_kernel_sizes[i][0] = 10 * (i + 1)
            self.multi_kernel_sizes = multi_kernel_sizes

        self.conv_kernel_dim = kernel_dim
        if out_ch.size != 4:
            raise Exception(
                "There are 4 convolutions, out_ch must have one dim with size 4"
            )
        if multi_kernel_sizes.shape[1] != 2:
            raise Exception(
                "Error, second dimension of kernel_dim needs to be 2 for Conv2D"
            )
        if kernel_dim.shape[0] != 3:
            raise Exception(
                """Number of conv layer with variable filter size is 3,
                first dimensions must have length 3"""
            )

        self.model = nn.Sequential(
            MultiKernelConv2D(in_ch, out_ch[0], multi_kernel_sizes),
            nn.Conv2d(2 * out_ch[0] * multi_kernel_sizes.shape[0], out_ch[1], kernel_dim[0]), 
            nn.ELU(alpha=1.0),
            SeparableConv2d(out_ch[1], out_ch[2], 1, kernel_dim[1]),
            nn.BatchNorm2d(out_ch[2]),
            nn.ELU(alpha=1.0),
            nn.AdaptiveMaxPool2d((5, 3)),
            nn.Dropout2d(0.2),
            SeparableConv2d(out_ch[2], out_ch[3], 1, kernel_dim[2]),
            nn.BatchNorm2d(out_ch[3]),
            nn.ELU(alpha=1.0),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ELU(alpha=1.0),
            nn.Linear(128, number_of_classes)
        )

    def forward(self, x):
        # assumes an input of dimension (B,C,L)
        x = x.unsqueeze(1)
        x = x.permute([0,1,3,2])
        output = self.model(x)
        return output