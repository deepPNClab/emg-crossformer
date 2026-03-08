# Taken from selfEEG.

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils import _reset_seed

__all__ = [
    "ResNet1DEncoder",
    "ResNet1D"
]

class BasicBlock(nn.Module):

    def __init__(self, inplanes: int, planes: int, kernLength: int = 7, stride: int = 1):

        super(BasicBlock, self).__init__()
        self.stride = stride

        self.conv1 = nn.Conv2d(
            inplanes,
            planes,
            kernel_size=(1, kernLength),
            stride=(1, stride),
            padding=(0, kernLength // 2),
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            planes,
            planes,
            kernel_size=(1, kernLength),
            stride=(1, 1),
            padding=(0, kernLength // 2),
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(planes)

        if inplanes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    inplanes,
                    planes,
                    kernel_size=(1, kernLength),
                    stride=(1, stride),
                    padding=(0, kernLength // 2),
                    bias=False,
                ),
                nn.BatchNorm2d(planes),
            )
        else:
            self.downsample = lambda x: x

    def forward(self, x):
        residual = self.downsample(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += residual
        out = self.relu(out)
        return out


class ResNet1DEncoder(nn.Module):

    def __init__(
        self,
        Chans: int,
        block: nn.Module = BasicBlock,
        Layers: list = [2, 2, 2, 2],
        inplane: int = 16,
        kernLength: int = 7,
        preBlock: nn.Module = None,
        postBlock: nn.Module = None,
        seed: int = None,
    ):

        super(ResNet1DEncoder, self).__init__()
        _reset_seed(seed)

        self.inplane = inplane
        self.kernLength = kernLength
        # Checks on the Layer list
        if len(Layers) < 4:
            Layers = Layers + [1 for _ in range(4 - len(Layers))]
        else:
            Layers = Layers[:4]
        if any(Layers):
            Layers = [i if i > 0 else 1 for i in Layers]
        for i in Layers:
            if not isinstance(i, int):
                raise ValueError("Layers must be a length 4 list of positive integers")

        # PRE-RESIDUAL
        if preBlock is None:
            self.preBlocks = nn.Sequential(
                nn.Conv2d(
                    1,
                    self.inplane,
                    kernel_size=(1, kernLength),
                    stride=(1, 2),
                    padding=(0, kernLength // 2),
                    bias=False,
                ),
                nn.BatchNorm2d(self.inplane),
                nn.ReLU(inplace=True),
            )
        else:
            self.preBlocks = preBlock

        #  RESIDUAL BLOCKS
        self.layer1 = self._make_layer(
            block, self.inplane, Layers[0], kernLength=kernLength, stride=1
        )
        self.layer2 = self._make_layer(
            block, self.inplane * 2, Layers[1], kernLength=kernLength, stride=2
        )
        self.layer3 = self._make_layer(
            block, self.inplane * 2, Layers[2], kernLength=kernLength, stride=2
        )
        self.layer4 = self._make_layer(
            block, self.inplane * 2, Layers[3], kernLength=kernLength, stride=2
        )

        #  POST-RESIDUAL
        if postBlock is None:
            self.postBlocks = nn.AdaptiveAvgPool2d((Chans, 1))
        else:
            self.postBlocks = postBlock

        # WEIGHT INITIALIZATION
        self.initialize()

    def initialize(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, kernLength=7, stride=1, **kwarg):
        strides = [stride] + [1] * (blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.inplane, planes, kernLength, stride))
            self.inplane = planes

        return nn.Sequential(*layers)

    def forward(self, x):
        x = torch.unsqueeze(x, 1)

        x1 = self.preBlocks(x)

        x2 = self.layer1(x1)
        x2 = self.layer2(x2)
        x2 = self.layer3(x2)
        x2 = self.layer4(x2)
        x2 = self.postBlocks(x2)
        embeddings = x2.view(x2.size(0), -1)
        return embeddings


class ResNet1D(nn.Module):

    def __init__(
        self,
        nb_classes: int,
        Chans: int,
        Samples: int,
        block: nn.Module = BasicBlock,
        Layers: "list of 4 int" = [2, 2, 2, 2],
        inplane: int = 16,
        kernLength: int = 7,
        preBlock: nn.Module = None,
        postBlock: nn.Module = None,
        classifier: nn.Module = None,
        return_logits: bool = True,
        seed: int = None,
    ):

        super(ResNet1D, self).__init__()
        self.nb_classes = nb_classes
        self.return_logits = return_logits

        # bypass encoder default for a postblock tuned for EMG decoding
        # classifier is overwritten for compatibility
        if postBlock is None:
            postBlock = nn.Sequential(
                nn.Conv2d(
                    inplane*8,
                    inplane,
                    kernel_size=(1, kernLength),
                    stride=(1, 1),
                    padding= "valid",
                    bias=False,
                ),
                nn.AdaptiveAvgPool2d((inplane, 16)),
            )
            classifier = nn.Linear(inplane*inplane*16, 41)
        
        # Encoder
        self.encoder = ResNet1DEncoder(
            Chans=Chans,
            block=block,
            Layers=Layers,
            inplane=inplane,
            kernLength=kernLength,
            preBlock=preBlock,
            postBlock=postBlock,
            seed=seed,
        )

        # Classifier
        _reset_seed(seed)
        if classifier is None:
            self.Dense = nn.Linear(
                Chans * self.encoder.inplane,
                1 if nb_classes <= 2 else nb_classes
            )
        else:
            self.Dense = classifier

    def forward(self, x):
        x = self.encoder(x)
        x = self.Dense(x)
        if not (self.return_logits):
            if self.nb_classes <= 2:
                x = torch.sigmoid(x)
            else:
                x = F.softmax(x, dim=1)
        return x

