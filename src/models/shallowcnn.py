import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils import _reset_seed

__all__ = ["ShallowCNN"]


class ShallowCNN(nn.Module):
    def __init__(self, input_dimension=(12,200), num_classes=41, seed=None):
        super(ShallowCNN, self).__init__()
        _reset_seed(seed)
        C, T = input_dimension[0], input_dimension[1] 
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(1,C), padding="same"),
            nn.ReLU(),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=3, stride=(1,2))
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=5, padding="same"),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=3, stride=(1,2))
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(C-4,1), padding="valid"),
            nn.ReLU(),
        )
        self.block5 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=1, padding="same"),
            nn.Flatten(),
        )
        self.fcn = nn.Linear(self._get_emb_dim(torch.randn(1,C,T)), num_classes)

    @torch.no_grad()
    def _get_emb_dim(self, x):
        x = x.unsqueeze(1)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        return x.shape[-1]
        
    
    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.fcn(x)
        return x
