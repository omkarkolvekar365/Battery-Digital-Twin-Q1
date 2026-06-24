# ============================================================
# model_architecture.py
# Physics-Informed Battery Digital Twin
# CNN + BiLSTM + MultiHead Attention
# ============================================================

import tensorflow as tf

from tensorflow.keras.models import Model

from tensorflow.keras.layers import (
    Input,
    Conv1D,
    BatchNormalization,
    Activation,
    Bidirectional,
    LSTM,
    MultiHeadAttention,
    Add,
    GlobalAveragePooling1D,
    Dense,
    Dropout
)

from tensorflow.keras.optimizers import Adam

from physics_losses import (
    get_loss_dictionary,
    get_loss_weights
)

# ============================================================
# Conv Block
# ============================================================

def conv_block(
    x,
    filters,
    kernel_size=3
):

    x = Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        padding="same"
    )(x)

    x = BatchNormalization()(x)

    x = Activation("relu")(x)

    return x

# ============================================================
# BiLSTM Block
# ============================================================

def bilstm_block(
    x,
    units,
    dropout_rate=0.3
):

    x = Bidirectional(
        LSTM(
            units,
            return_sequences=True
        )
    )(x)

    x = Dropout(
        dropout_rate
    )(x)

    return x

# ============================================================
# Attention Block
# ============================================================

def attention_block(
    x,
    num_heads=4,
    key_dim=32
):

    attention_layer = MultiHeadAttention(
        num_heads=num_heads,
        key_dim=key_dim,
        name="multihead_attention"
    )

    attention_output = attention_layer(
        x,
        x
    )

    x = Add()(
        [x, attention_output]
    )

    return x

# ============================================================
# Output Head
# ============================================================

def output_head(
    shared,
    name
):

    x = Dense(
        128,
        activation="relu"
    )(shared)

    x = Dropout(
        0.3
    )(x)

    x = Dense(
        64,
        activation="relu"
    )(x)

    output = Dense(
        1,
        activation="linear",
        name=name
    )(x)

    return output

# ============================================================
# Build Model
# ============================================================

def build_battery_model(

    sequence_length,

    num_features,

    learning_rate=1e-3,

    conv_filters_1=64,

    conv_filters_2=128,

    lstm_units_1=128,

    lstm_units_2=64,

    dropout_rate=0.3,

    attention_heads=4

):

    inputs = Input(

        shape=(
            sequence_length,
            num_features
        ),

        name="battery_input"
    )

    # ========================================================
    # CNN FEATURE EXTRACTION
    # ========================================================

    x = conv_block(
        inputs,
        conv_filters_1
    )

    x = conv_block(
        x,
        conv_filters_2
    )

    # ========================================================
    # TEMPORAL LEARNING
    # ========================================================

    x = bilstm_block(
        x,
        lstm_units_1,
        dropout_rate
    )

    x = bilstm_block(
        x,
        lstm_units_2,
        dropout_rate
    )

    # ========================================================
    # ATTENTION
    # ========================================================

    x = attention_block(
        x,
        num_heads=attention_heads,
        key_dim=32
    )

    # ========================================================
    # GLOBAL REPRESENTATION
    # ========================================================

    x = GlobalAveragePooling1D()(x)

    shared = Dense(
        256,
        activation="relu",
        name="shared_representation"
    )(x)

    shared = Dropout(
        dropout_rate
    )(shared)

    # ========================================================
    # MULTI-TASK OUTPUTS
    # ========================================================

    soc_output = output_head(
        shared,
        "soc_output"
    )

    soh_output = output_head(
        shared,
        "soh_output"
    )

    rul_output = output_head(
        shared,
        "rul_output"
    )

    capacity_output = output_head(
        shared,
        "capacity_output"
    )

    health_output = output_head(
        shared,
        "health_output"
    )

    model = Model(

        inputs=inputs,

        outputs=[

            soc_output,

            soh_output,

            rul_output,

            capacity_output,

            health_output
        ],

        name="Physics_Informed_Battery_Digital_Twin"
    )

    optimizer = Adam(
        learning_rate=learning_rate
    )

    model.compile(

        optimizer=optimizer,

        loss=get_loss_dictionary(),

        loss_weights=get_loss_weights(),

        metrics={
            "soc_output": ["mae"],
            "soh_output": ["mae"],
            "rul_output": ["mae"],
            "capacity_output": ["mae"],
            "health_output": ["mae"]
        }
    )

    return model

# ============================================================
# Attention Extractor
# ============================================================

def build_attention_model(
    trained_model
):

    attention_layer = trained_model.get_layer(
        "multihead_attention"
    )

    attention_model = Model(

        inputs=trained_model.input,

        outputs=attention_layer.output
    )

    return attention_model

# ============================================================
# Model Summary Utility
# ============================================================

def print_model_summary(

    sequence_length,

    num_features

):

    model = build_battery_model(

        sequence_length=sequence_length,

        num_features=num_features
    )

    model.summary()

    total_params = model.count_params()

    print("\n")

    print("=" * 60)

    print(
        f"Total Parameters: {total_params:,}"
    )

    print("=" * 60)

# ============================================================
# Debug Test
# ============================================================

if __name__ == "__main__":

    SEQ_LEN = 20

    FEATURES = 23

    model = build_battery_model(

        sequence_length=SEQ_LEN,

        num_features=FEATURES
    )

    model.summary()

    dummy_input = tf.random.normal(
        (
            8,
            SEQ_LEN,
            FEATURES
        )
    )

    outputs = model(
        dummy_input
    )

    print("\nOutput Shapes:\n")

    for output in outputs:

        print(output.shape)