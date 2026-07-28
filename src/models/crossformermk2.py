import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

import numpy as np

from ..utils import _reset_seed
from ..handcrafted import extract_all_features_pt
from .layers import PositionalEmbedding
from .params import CROSSFORMER_SETTING, DECODER_LAYER_DEFAULT

__all__ = ["EMGCrossFormerMK2"]

class EMGCrossFormerMK2(nn.Module):
    """
    variant of EMGCrossFormer with the 2D multikernel encoder taken
    and slighlty adapted from the MKCNN model.
    """

    def __init__(
        self,
        embedding_size: int = 128,
        nqueries:       int = 41,
        encoder1_args: dict = {},
        encoder2_args: dict = {},
        encoder3_args: dict = {},
        decoder_args:  dict = CROSSFORMER_SETTING['dec'],
        seed:           int = None,
        mean_hc:      float = None,
        std_hc:       float = None,
    ):
        _reset_seed(seed)
        super(EMGCrossFormerMK2, self).__init__()
        self.encoder1 = MultiKernel2dEnc(**encoder1_args)
        self.encoder2 = MultiKernel2dEnc(**encoder2_args)
        self.encoder3 = MultiKernel2dEnc(**encoder3_args)

        self.positional_embedding = PositionalEmbedding(embedding_size)
        self.mode_token_1 = torch.nn.Parameter(torch.randn(1, embedding_size))
        self.mode_token_2 = torch.nn.Parameter(torch.randn(1, embedding_size))

        # set specific decoding layer for the transformer decoder
        if decoder_args.get("decoder_layer", DECODER_LAYER_DEFAULT)['activation'] == "swiglu":
            pointer_to_decoder_layer = SwiGLUDecoderLayer
            # change to relu to avoid initialization error, internally is swiglu
            decoder_args.get("decoder_layer", DECODER_LAYER_DEFAULT)['activation'] = "gelu"
        else:
            pointer_to_decoder_layer = nn.TransformerDecoderLayer
        
        self.fuser1 = pointer_to_decoder_layer(
            batch_first=True,
            **decoder_args.get("decoder_layer", DECODER_LAYER_DEFAULT)
        )
        self.fuser2 = pointer_to_decoder_layer(
            batch_first=True,
            **decoder_args.get("decoder_layer", DECODER_LAYER_DEFAULT)
        )

        _reset_seed(seed)
        self.nqueries = nqueries
        self.class_queries = torch.nn.Parameter(torch.randn(nqueries, embedding_size), requires_grad=True)
        self.decoder = nn.TransformerDecoder(
            decoder_layer = pointer_to_decoder_layer(
                batch_first=True,
                **decoder_args.get("decoder_layer", DECODER_LAYER_DEFAULT)
            ),
            num_layers = decoder_args.get("num_layers", 4),
            norm = decoder_args.get("norm", None)
        )

        # Reinitialize each decoder layer
        for i in range(decoder_args.get("num_layers", 4)):
            self.decoder.layers[i] = pointer_to_decoder_layer(
                batch_first=True,
                **decoder_args.get("decoder_layer", DECODER_LAYER_DEFAULT)
            )

        self.mlp_classifier = nn.Sequential(
            nn.Linear(embedding_size, embedding_size),
            nn.ReLU(),
            nn.Linear(embedding_size, 1)
        )

        # Auxiliary classifier for the Encoder and the Fuser
        self.aux_classifier_enc = nn.Linear(embedding_size, nqueries)
        self.aux_classifier_fuse = nn.Linear(embedding_size, nqueries)

        # Auxiliary linear layer for the hand crafted features
        self.hand_linear = nn.Linear(embedding_size, 29*12)

        # buffers for standardizing hand crafted features
        self.register_buffer("hand_mean", mean_hc)
        self.register_buffer("hand_std", std_hc)

    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor = None, x3: torch.Tensor = None):

        B = x1.shape[0]
        ch1, ch2, ch3 = x1.shape[1], x2.shape[1], x3.shape[1]

        feat1 = self.encoder1(x1) # [B, L1, embed]

        if self.training:
            # Auxiliary Signal 1: encoder 1 classification and contrastive loss
            enc_pooled = feat1.mean(dim=1) 
            logits_aux_enc = self.aux_classifier_enc(enc_pooled)
        
        feat1 += self.positional_embedding(feat1)
        
        if x2 is not None:
            feat2 = self.encoder2(x2) # [B, L2, embed]
            
            if self.training:
                # Auxiliary Signal 2: encoder 2 contrastive loss
                enc_pooled_2 = feat2.mean(dim=1)  
            
            feat2 += self.mode_token_1.expand(B, -1, -1) 
            feat2 += self.positional_embedding(feat2)
        else:
            feat2 = self.mode_token_1.expand(B, -1, -1)

        if x3 is not None:
            feat3 = self.encoder3(x3) # [B, L3, embed]
            
            if self.training:
                # Auxiliary Signal 3: encoder 3 contrastive loss
                enc_pooled_3 = feat3.mean(dim=1)  
            
            feat3 += self.mode_token_2.expand(B, -1, -1) 
            feat3 += self.positional_embedding(feat3)
        else:
            feat3 = self.mode_token_2.expand(B, -1, -1)

        fused = self.fuser1(feat1, memory=feat2) # [B, L1, embed]
        fused = self.fuser2(fused, memory=feat3) # [B, L1, embed]

        if self.training:
            # Auxiliary Signal 3: fused classification and contrastive loss
            fuse_pooled = fused.mean(dim=1)
            logits_aux_fuse = self.aux_classifier_fuse(fuse_pooled)

        Q = self.class_queries.expand(B, -1, -1)

        Y = self.decoder(Q, memory=fused) # [B, nquery, embed]
        logits = self.mlp_classifier(Y).squeeze(-1) # [B, nquery=nclasses]

        if self.training:
            # extract and scale handcrafted features
            if ch1 == 8 and ch2 == 4:
                hand_feat = extract_all_features_pt(torch.cat((x1, x2), 1))
            else:
                hand_feat = extract_all_features_pt(x1)
            hand_feat = (hand_feat - self.hand_mean)/(self.hand_std + 1e-8)
            
            Ymean = Y.mean(dim=1)
            hand_pred = self.hand_linear(Ymean)

            return (
                logits, Ymean,
                logits_aux_enc, logits_aux_fuse,
                hand_feat, hand_pred,
                enc_pooled, enc_pooled_2, enc_pooled_3
            )
        else:
            return logits


class CircularConv2d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        pad_lrtb,
        stride=1,
        bias=True,
        device=None,
        split_circular_at = None
    ):
        super(CircularConv2d, self).__init__()

        self.conv_no_pad = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            bias=bias,
            stride=stride,
            device=device
        )
        self.pad = pad_lrtb
        self.split_circular_at = split_circular_at

    def forward(self, x):
        if self.split_circular_at:
            circ_ch = x[..., :self.split_circular_at]
            other_ch = x[..., self.split_circular_at:]
            x1 = nn.functional.pad(circ_ch, pad=self.pad, mode='circular')
            x2 = torch.cat((x1, other_ch), dim=-1)
            return self.conv_no_pad(x2)
        else:
            x = nn.functional.pad(x, pad=self.pad, mode='circular')
            return self.conv_no_pad(x)


# Convolution to reduce parameter number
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

class MKBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_sizes=None,
        split_circular_at=None
    ):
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
        super(MKBlock, self).__init__()
        if kernel_sizes is None:
            kernel_sizes = np.full((5, 2), [1, 3]).astype(int)
        for i in range(5):
            kernel_sizes[i][0] = 10 * (i + 1)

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
                CircularConv2d(
                    in_channels, out_channels, tuple(kernel_sizes[k]),
                    pad_lrtb=(
                        round(kernel_sizes[k][1] / 2),
                        round(kernel_sizes[k][1] / 2), 
                        0, 0
                    ),
                    split_circular_at = split_circular_at
                ),
                nn.BatchNorm2d(out_channels),
                nn.ZeroPad2d((0, 0, self.padd_list[k][0], self.padd_list[k][1])),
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


class MultiKernel2dEnc(nn.Module):
    def __init__(
        self,
        out_ch              = np.array([32, 128, 128, 128]),
        in_ch               = 1,
        multi_kernel_sizes  = None,
        kernel_dim          = np.array([1, 3, 3]),
        number_of_classes   = 41,
        split_circular_at   = None
    ):
        super(MultiKernel2dEnc, self).__init__()
        if multi_kernel_sizes is not None:
            self.multi_kernel_sizes = multi_kernel_sizes
        else:
            multi_kernel_sizes = np.full((5, 2), [1, 3]).astype(int)
            for i in range(5):
                multi_kernel_sizes[i][0] = 10 * (i + 1)
            self.multi_kernel_sizes = multi_kernel_sizes

        self.conv_kernel_dim = kernel_dim
        if out_ch.size != 4:
            raise Exception("out_ch must have length 4")
        if multi_kernel_sizes.shape[1] != 2:
            raise Exception("kernels must have size 2 for conv2d")
        if kernel_dim.shape[0] != 3:
            raise Exception("kernel_dim must have length 3")

        self.encoder = nn.Sequential(
            MKBlock(in_ch, out_ch[0], multi_kernel_sizes, split_circular_at),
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
            nn.Flatten(2),
        )

    def forward(self, x):
        # assumes an input of dimension (B,C,L)
        x = x.unsqueeze(1)
        x = x.permute([0,1,3,2])
        output = self.encoder(x)
        return output.permute(0,2,1)


class SwiGLU(nn.Module):
    def forward(self, x):
        x, gate = x.chunk(2, dim=-1)
        return x * F.silu(gate)


class SwiGLUDecoderLayer(nn.TransformerDecoderLayer):
    def __init__(
        self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation='gelu',
        layer_norm_eps=1e-05, batch_first=True, norm_first=False,
        bias=True, device=None, dtype=None):
        super().__init__(
            d_model, nhead, dim_feedforward, dropout, activation, layer_norm_eps,
            batch_first, norm_first, bias, device, dtype
        )

        # replace feedforward with SwiGLU version
        self.linear1 = nn.Linear(d_model, dim_feedforward * 2)
        self.activation = SwiGLU()
        self.linear2 = nn.Linear(dim_feedforward, d_model)
    
    def _ff_block(self, x: Tensor) -> Tensor:
        x_proj = self.linear1(x)
        x1, x2 = x_proj.chunk(2, dim=-1)
        x = x1 * F.silu(x2)   # SwiGLU
        x = self.linear2(self.dropout(x))
        return self.dropout3(x)

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Tensor | None = None,
        memory_mask: Tensor | None = None,
        tgt_key_padding_mask: Tensor | None = None,
        memory_key_padding_mask: Tensor | None = None,
        tgt_is_causal: bool = False,
        memory_is_causal: bool = False,
    ) -> Tensor:
        x = tgt
        if self.norm_first:
            x = x + self._sa_block(
                self.norm1(x), tgt_mask, tgt_key_padding_mask, tgt_is_causal
            )
            x = x + self._mha_block(
                self.norm2(x),
                memory,
                memory_mask,
                memory_key_padding_mask,
                memory_is_causal,
            )
            x = x + self._ff_block(self.norm3(x))
        else:
            x = self.norm1(
                x + self._sa_block(x, tgt_mask, tgt_key_padding_mask, tgt_is_causal)
            )
            x = self.norm2(
                x
                + self._mha_block(
                    x, memory, memory_mask, memory_key_padding_mask, memory_is_causal
                )
            )
            x = self.norm3(x + self._ff_block(x))

        return x