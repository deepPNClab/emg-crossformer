import torch
import torch.nn as nn
import math

__all__ = [
    "PositionalEmbedding"
]


class PositionalEmbedding(nn.Module):

    def __init__(
        self,
        d_model: int,
        max_len: int = 256,
        n: int = 10000
    ):
        super(PositionalEmbedding, self).__init__()
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term1 = torch.pow(n, torch.arange(0, math.ceil(d_model/2))/d_model)
        if d_model%2 == 0:
            div_term2 = div_term1
        else:
            div_term2 = div_term1[:-1]
        
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position/div_term1)
        pe[0, :, 1::2] = torch.cos(position/div_term2)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[0,:x.size(1)]