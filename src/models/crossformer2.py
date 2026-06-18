import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..utils import _reset_seed
from ..handcrafted import extract_all_features_pt
from .layers import PositionalEmbedding
from .params import CROSSFORMER_SETTING, DECODER_LAYER_DEFAULT

__all__ = ["EMGCrossFormer2"]

class EMGCrossFormer2(nn.Module):
    """
    Variant of EMGCrossFormer for ninapro's DB10
    supporting three modalities (sEMG, IMU, Gaze) as input
    """

    def __init__(
        self,
        embedding_size: int = 128,
        nqueries:       int = 41,
        encoder1_args: dict = CROSSFORMER_SETTING['enc1'],
        encoder2_args: dict = CROSSFORMER_SETTING['enc2'],
        encoder3_args: dict = CROSSFORMER_SETTING['enc3'],
        decoder_args:  dict = CROSSFORMER_SETTING['dec'],
        seed:           int = None,
        mean_hc:      float = None,
        std_hc:       float = None,
    ):
        _reset_seed(seed)
        super(EMGCrossFormer2, self).__init__()
        self.encoder1 = FeatureExtractor(**encoder1_args)
        self.encoder2 = FeatureExtractor(**encoder2_args)
        self.encoder3 = FeatureExtractor(**encoder3_args)

        self.positional_embedding = PositionalEmbedding(embedding_size)
        self.mode_token = torch.nn.Parameter(torch.randn(1, embedding_size))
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

    
    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor = None,
        x3: torch.Tensor = None
    ):
        # input are expected to be
        # x1 = [B, 8, 150] , x2 = [B, 4, 150] for only sEMG
        # x1 = [B, 12, 150] , x2 = [B, 36, 150] for sEMG + IMU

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
            
            feat2 += self.mode_token.expand(B, -1, -1) 
            feat2 += self.positional_embedding(feat2)
        else:
            feat2 = self.mode_token.expand(B, -1, -1)


        if x3 is not None:
            feat3 = self.encoder3(x3)                    # [B, L2, embed]
            
            if self.training:
                enc_pooled_3 = feat3.mean(dim=1)  
            
            feat3 += self.mode_token_2.expand(B, -1, -1) 
            feat3 += self.positional_embedding(feat3)
        else:
            feat3 = self.mode_token_2.expand(B, -1, -1)


        fused = self.fuser1(feat1, memory=feat2)          # [B, L1+1, embed]
        fused = self.fuser2(fused, memory=feat2)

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


class DepthwiseBlock(nn.Module):

    def __init__(
        self,
        channels,
        depthwise_multiplier = 2,
        kernel_length        = 41,
        pooling_length       = 2,
        pooling_stride       = 2,
        dropout_rate         = 0.025,
        elu_alpha            = .1,
        batch_momentum       = 0.25,
        seed                 = None
    ):
        super(DepthwiseBlock, self).__init__()
        _reset_seed(seed)
        
        feature_1 = channels * depthwise_multiplier
        self.block_1 = nn.Sequential(
            nn.Conv1d(
                channels, feature_1, kernel_length, padding='same', groups=channels
            ),
            nn.BatchNorm1d(feature_1, momentum=batch_momentum),
            nn.ELU(elu_alpha),
            nn.AvgPool1d(pooling_length, pooling_stride),
            nn.Dropout1d(dropout_rate)
        )

        self.block_2 = nn.Sequential(
            nn.Conv1d(
                feature_1, feature_1, kernel_length, padding='same', groups=feature_1
            ),
            nn.BatchNorm1d(feature_1, momentum=batch_momentum),
            nn.ELU(elu_alpha),
        )

    @torch.no_grad()
    def _get_output_dimension(self, x):
        return self.forward(x).shape

    def forward(self, x):
        x = self.block_1(x)
        x1 = self.block_2(x)
        return x + x1 


class FeatureExtractor(nn.Module):

    def __init__(
        self,
        input_dimension: tuple[int, int] = (8, 200),
        block_number: int = 2,
        embedding_dimension: int = 256,
        encoder_block_args: dict = None,
        seed: int = None
    ):
        _reset_seed(seed)
        super(FeatureExtractor, self).__init__()

        channels, signal_length = input_dimension[0], input_dimension[1]
        new_channel = channels
        layers = []
        for i in range(block_number):
            layers.append(
                DepthwiseBlock(new_channel, **encoder_block_args)
            )
            new_channel = layers[i]._get_output_dimension(
                torch.randn(1, new_channel, signal_length)
            )[1]
        
        self.extractor = nn.Sequential(*layers)
        self.depthwise_output = self._get_output_dimension(
            torch.randn(1,channels, signal_length)
        )
        
        #self.linear_projector = nn.Linear(self.depthwise_output[1], embedding_dimension)
        self.linear_projector = nn.Sequential(
            nn.Linear(self.depthwise_output[1], embedding_dimension),
            nn.LeakyReLU(),
            nn.Linear(embedding_dimension, embedding_dimension)
        )


    @torch.no_grad()
    def _get_output_dimension(self, x):
        return self.extractor(x).shape
    
    def forward(self, x):
        x = self.extractor(x)
        x = torch.permute(x, [0, 2, 1])
        x = self.linear_projector(x)
        return x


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