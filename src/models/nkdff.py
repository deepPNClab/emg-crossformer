import copy
import torch
import torch.nn as nn
from ..utils import _reset_seed

__all__ = ["NKDFF", "ACCNKDFF"]

class NKDFF(nn.Module):

    def __init__(
        self,
        input_dim = (12, 200),
        nclasses  = 41,
        seed      = 42
    ):
        super(NKDFF, self).__init__()
        _reset_seed(seed)

        self.conv_block_1_left = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=(1,5), stride=(1,2), padding=(0,0)),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(1,2), stride=(1,2)),
            nn.Conv2d(8, 16, kernel_size=(1,5), stride=(1,2), padding=(0,0)),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(1,2), stride=(1,2)),
        )
        self.conv_block_1_right = copy.deepcopy(self.conv_block_1_left)

        self.conv_block_2_left = nn.Sequential(
            nn.Conv2d(16, 24, kernel_size=(1,3), stride=(1,1), padding=(0,0)),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.Conv2d(24, 32, kernel_size=(1,3), stride=(1,1), padding=(0,0)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=(6,1), stride=(1,1), padding=(3,0)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.conv_block_2_right = copy.deepcopy(self.conv_block_2_left)

        self.conv_block_3_left = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(1,5), stride=(1,1), padding=(0,0)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(1,2), stride=(1,2)),
            nn.Conv2d(32, 32, kernel_size=(6,1), stride=(1,1), padding=(3,0)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.conv_block_3_right = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=(1,5), stride=(1,1), padding=(0,0)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(1,2), stride=(1,2)),
            nn.Conv2d(32, 32, kernel_size=(6,1), stride=(1,1), padding=(3,0)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )

        self.flatten = nn.Flatten()

        fc_left, fc_right = self._get_fc_dimension(input_dim)

        self.fc_block_1_left = nn.Sequential(
            nn.Linear(fc_left, 128),
            nn.Dropout(0.2),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.Dropout(0.2),
            nn.ReLU(),
        )

        self.fc_block_1_right = nn.Sequential(
            nn.Linear(fc_right, 128),
            nn.Dropout(0.2),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.Dropout(0.2),
            nn.ReLU(),
        )

        self.classifier = nn.Linear(128, nclasses)

    @torch.no_grad()
    def _get_fc_dimension(self, input_dim):
        dummy_input = torch.randn(1, *input_dim)
        dummy_input = dummy_input.unsqueeze(1)
        x1, x2 = dummy_input[..., :6, :], dummy_input[..., 6:, :]
        x1 = self.conv_block_1_left(x1)
        x2 = self.conv_block_1_right(x2)
        fused_right= x1 + x2
        x1 = self.conv_block_2_left(x1)
        x2 = self.conv_block_2_right(x2)
        fused_left = x1 + x2
        fused_left = self.conv_block_3_left(fused_left)
        fused_right = self.conv_block_3_right(fused_right)
        fused_left_flat = self.flatten(fused_left)
        fused_right_flat = self.flatten(fused_right)
        return fused_left_flat.shape[1], fused_right_flat.shape[1]


    def forward(self, x):

        # note: reported dimensions are for x = [1, 12, 400]
        # as proposed by original authors.
        # The window length can be reduced to 200ms
        # lower values are not supported by the architecture without further modifications
        # to conv kernels and pooling dimensions/strides

        x = x.unsqueeze(1)
        x1, x2 = x[..., :6, :], x[..., 6:, :]

        x1 = self.conv_block_1_left(x1)    # torch.Size([1, 16, 6, 24])
        x2 = self.conv_block_1_right(x2)   # torch.Size([1, 16, 6, 24])

        fused_right= x1 + x2               # torch.Size([1, 16, 6, 24])

        x1 = self.conv_block_2_left(x1)    # torch.Size([1, 32, 7, 20])
        x2 = self.conv_block_2_right(x2)   # torch.Size([1, 32, 7, 20])

        fused_left = x1 + x2               # torch.Size([1, 32, 7, 20])

        fused_left = self.conv_block_3_left(fused_left)  # torch.Size([1, 32, 8, 8])
        fused_right = self.conv_block_3_right(fused_right) # torch.Size([1, 32, 7, 10])

        fused_left_flat = self.flatten(fused_left)    # torch.Size([1, 2048])
        fused_right_flat = self.flatten(fused_right)  # torch.Size([1, 2240])

        fc_emb_left = self.fc_block_1_left(fused_left_flat)     # torch.Size([1, 64])
        fc_emb_right = self.fc_block_1_right(fused_right_flat)  # torch.Size([1, 64])

        fused_fc = torch.cat((fc_emb_left, fc_emb_right), dim=1)  # torch.Size([1, 128])

        output = self.classifier(fused_fc)  # torch.Size([1, 41])

        return output



class ACCNKDFF(nn.Module):

    def __init__(
        self,
        input_dim     = (12, 200),
        input_dim_acc = (36, 200),
        nclasses      = 41,
        seed          = 42
    ):
        super(ACCNKDFF, self).__init__()
        _reset_seed(seed)

        self.conv_block_1_left = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=(1,5), stride=(1,2), padding=(0,0)),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(1,2), stride=(1,2)),
            nn.Conv2d(8, 16, kernel_size=(1,5), stride=(1,2), padding=(0,0)),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(1,2), stride=(1,2)),
        )
        self.conv_block_1_right = copy.deepcopy(self.conv_block_1_left)

        self.conv_block_2_left = nn.Sequential(
            nn.Conv2d(16, 24, kernel_size=(1,3), stride=(1,1), padding=(0,0)),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.Conv2d(24, 32, kernel_size=(1,3), stride=(1,1), padding=(0,0)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=(6,1), stride=(1,1), padding=(3,0)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.conv_block_2_right = copy.deepcopy(self.conv_block_2_left)

        self.conv_block_3_left = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(1,5), stride=(1,1), padding=(0,0)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(1,2), stride=(1,2)),
            nn.Conv2d(32, 32, kernel_size=(6,1), stride=(1,1), padding=(3,0)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.conv_block_3_right = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=(1,5), stride=(1,1), padding=(0,0)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(1,2), stride=(1,2)),
            nn.Conv2d(32, 32, kernel_size=(6,1), stride=(1,1), padding=(3,0)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )

        self.flatten = nn.Flatten()

        # acc branch
        self.conv_block_1_acc = copy.deepcopy(self.conv_block_1_left)
        self.conv_block_4_acc = nn.Sequential(
            nn.Conv2d(16, 24, kernel_size=(1,3), stride=(1,1), padding=(0,0)),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.Conv2d(24, 32, kernel_size=(1,3), stride=(1,1), padding=(0,0)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.conv_block_5_acc = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(3,1), stride=(3,1), padding=(0,0)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=(1,5), stride=(1,1), padding=(0,0)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(1,2), stride=(1,2)),
            nn.Conv2d(32, 32, kernel_size=(12,1), stride=(1,1), padding=(6,0)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )

        fc_left, fc_right, fc_acc = self._get_fc_dimension(input_dim, input_dim_acc)

        self.fc_block_1_left = nn.Sequential(
            nn.Linear(fc_left, 128),
            nn.Dropout(0.2),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.Dropout(0.2),
            nn.ReLU(),
        )

        self.fc_block_1_right = nn.Sequential(
            nn.Linear(fc_right, 128),
            nn.Dropout(0.2),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.Dropout(0.2),
            nn.ReLU(),
        )

        self.fc_block_1_acc = nn.Sequential(
            nn.Linear(fc_acc, 128),
            nn.Dropout(0.2),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.Dropout(0.2),
            nn.ReLU(),
        )

        self.classifier = nn.Linear(192, 41)

    @torch.no_grad()
    def _get_fc_dimension(self, input_dim, input_dim_acc):
        dummy_input = torch.randn(1, *input_dim)
        dummy_input = dummy_input.unsqueeze(1)
        x1, x2 = dummy_input[..., :6, :], dummy_input[..., 6:, :]
        x1 = self.conv_block_1_left(x1)
        x2 = self.conv_block_1_right(x2)
        fused_right= x1 + x2
        x1 = self.conv_block_2_left(x1)
        x2 = self.conv_block_2_right(x2)
        fused_left = x1 + x2
        fused_left = self.conv_block_3_left(fused_left)
        fused_right = self.conv_block_3_right(fused_right)
        fused_left_flat = self.flatten(fused_left)
        fused_right_flat = self.flatten(fused_right)

        dummy_input_acc = torch.randn(1, *input_dim_acc)
        dummy_input_acc = dummy_input_acc.unsqueeze(1)
        x = self.conv_block_1_acc(dummy_input_acc)
        x = self.conv_block_4_acc(x)
        x = self.conv_block_5_acc(x)
        fused_acc_flat = self.flatten(x)

        return fused_left_flat.shape[1], fused_right_flat.shape[1], fused_acc_flat.shape[1]


    def forward(self, x, xacc):

        # NOTE: reported dimensions are for x = [1, 12, 400]
        # as proposed by original authors.
        # The window length can be reduced to 200ms
        # lower values are not supported by the architecture without further modifications
        # to conv kernels and pooling dimensions/strides

        x = x.unsqueeze(1)
        x1, x2 = x[..., :6, :], x[..., 6:, :]

        x1 = self.conv_block_1_left(x1)    # torch.Size([1, 16, 6, 24])
        x2 = self.conv_block_1_right(x2)   # torch.Size([1, 16, 6, 24])

        fused_right= x1 + x2               # torch.Size([1, 16, 6, 24])

        x1 = self.conv_block_2_left(x1)    # torch.Size([1, 32, 7, 20])
        x2 = self.conv_block_2_right(x2)   # torch.Size([1, 32, 7, 20])

        fused_left = x1 + x2               # torch.Size([1, 32, 7, 20])

        fused_left = self.conv_block_3_left(fused_left)  # torch.Size([1, 32, 8, 8])
        fused_right = self.conv_block_3_right(fused_right) # torch.Size([1, 32, 7, 10])

        fused_left_flat = self.flatten(fused_left)    # torch.Size([1, 2048])
        fused_right_flat = self.flatten(fused_right)  # torch.Size([1, 2240])

        fc_emb_left = self.fc_block_1_left(fused_left_flat)     # torch.Size([1, 64])
        fc_emb_right = self.fc_block_1_right(fused_right_flat)  # torch.Size([1, 64])

        # acc branch before middle fusion
        xacc = xacc.unsqueeze(1)
        xacc = self.conv_block_1_acc(xacc)
        xacc = self.conv_block_4_acc(xacc)
        xacc = self.conv_block_5_acc(xacc)
        xacc = self.flatten(xacc)
        fc_emb_acc = self.fc_block_1_acc(xacc)

        fused_fc = torch.cat((fc_emb_left, fc_emb_right, fc_emb_acc), dim=1)  # torch.Size([1, 128])

        output = self.classifier(fused_fc)  # torch.Size([1, 41])

        return output
