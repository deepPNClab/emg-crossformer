__all__ = [
    "CROSSFORMER_SETTING",
    "DECODER_LAYER_DEFAULT",
]

CROSSFORMER_SETTING = {
    "enc1": {
        "input_dimension": (8, 200),
        "block_number": 2,
        "embedding_dimension": 128,
        "encoder_block_args": {
            "depthwise_multiplier": 2,
            "kernel_length": 41,
            "pooling_length": 2,
            "pooling_stride": 2,
            "dropout_rate": 0.025,
            "elu_alpha": .1,
            "batch_momentum": 0.25,
        },
        "seed": 42
    },
    "enc2": {
        "input_dimension": (4, 200),
        "block_number": 2,
        "embedding_dimension": 128,
        "encoder_block_args": {
            "depthwise_multiplier": 2,
            "kernel_length": 41,
            "pooling_length": 2,
            "pooling_stride": 2,
            "dropout_rate": 0.025,
            "elu_alpha": .1,
            "batch_momentum": 0.25,
        },
        "seed": 42
    },
    "enc3": {
        "input_dimension": (2, 200),
        "block_number": 2,
        "embedding_dimension": 128,
        "encoder_block_args": {
            "depthwise_multiplier": 2,
            "kernel_length": 41,
            "pooling_length": 2,
            "pooling_stride": 2,
            "dropout_rate": 0.025,
            "elu_alpha": .1,
            "batch_momentum": 0.25,
        },
        "seed": 42
    },
    "dec": {
        "decoder_layer": {
            "d_model": 128,
            "nhead": 8,
            "dim_feedforward": 128,
            "dropout": 0.0,
            "activation": "swiglu"
        },
        "num_layers": 8
    }
}

DECODER_LAYER_DEFAULT = {
    "d_model": 128,
    "nhead": 8,
    "dim_feedforward": 128,
    "dropout": 0.0,
    "activation": "gelu"
}