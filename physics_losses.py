# ============================================================
# physics_losses.py
# Physics-Informed Battery Digital Twin
# Custom Physics Constraints & Losses
# ============================================================

import tensorflow as tf

# ============================================================
# BASIC REGRESSION LOSSES
# ============================================================

def soc_loss(y_true, y_pred):

    return tf.reduce_mean(
        tf.abs(y_true - y_pred)
    )


def soh_loss(y_true, y_pred):

    return tf.reduce_mean(
        tf.square(y_true - y_pred)
    )


def rul_loss(y_true, y_pred):

    return tf.reduce_mean(
        tf.abs(y_true - y_pred)
    )


# ============================================================
# SOC PHYSICAL BOUNDS
# ============================================================

def soc_bounds_penalty(
    soc_pred
):

    lower_violation = tf.nn.relu(
        -soc_pred
    )

    upper_violation = tf.nn.relu(
        soc_pred - 100.0
    )

    penalty = tf.reduce_mean(
        lower_violation +
        upper_violation
    )

    return penalty


# ============================================================
# SOH PHYSICAL BOUNDS
# ============================================================

def soh_bounds_penalty(
    soh_pred
):

    lower_violation = tf.nn.relu(
        -soh_pred
    )

    upper_violation = tf.nn.relu(
        soh_pred - 100.0
    )

    penalty = tf.reduce_mean(
        lower_violation +
        upper_violation
    )

    return penalty


# ============================================================
# MONOTONIC SOH DEGRADATION
# ============================================================

def monotonic_soh_penalty(
    soh_pred
):

    diff = (
        soh_pred[:, 1:]
        -
        soh_pred[:, :-1]
    )

    violation = tf.nn.relu(
        diff
    )

    penalty = tf.reduce_mean(
        violation
    )

    return penalty


# ============================================================
# CAPACITY FADE MONOTONICITY
# ============================================================

def capacity_fade_penalty(
    fade_pred
):

    diff = (
        fade_pred[:, 1:]
        -
        fade_pred[:, :-1]
    )

    reverse_degradation = tf.nn.relu(
        -diff
    )

    penalty = tf.reduce_mean(
        reverse_degradation
    )

    return penalty


# ============================================================
# ENERGY CONSERVATION
# ============================================================

def energy_constraint_loss(
    voltage,
    current,
    predicted_energy
):

    actual_energy = (
        voltage *
        tf.abs(current)
    )

    loss = tf.reduce_mean(
        tf.square(
            predicted_energy
            -
            actual_energy
        )
    )

    return loss


# ============================================================
# HEALTH INDEX CONSISTENCY
# ============================================================

def health_index_penalty(
    health_pred,
    soh_pred
):

    health_norm = (
        health_pred / 100.0
    )

    soh_norm = (
        soh_pred / 100.0
    )

    return tf.reduce_mean(
        tf.square(
            health_norm
            -
            soh_norm
        )
    )


# ============================================================
# PHYSICS LOSS LAYER
# ============================================================

class PhysicsLossWeights:

    SOC_WEIGHT = 1.0

    SOH_WEIGHT = 1.0

    RUL_WEIGHT = 1.0

    MONOTONIC_WEIGHT = 0.1

    CAPACITY_WEIGHT = 0.1

    BOUNDS_WEIGHT = 0.05

    HEALTH_WEIGHT = 0.05


# ============================================================
# TOTAL MULTI-TASK LOSS
# ============================================================

def multitask_physics_loss(
    y_true_soc,
    y_pred_soc,

    y_true_soh,
    y_pred_soh,

    y_true_rul,
    y_pred_rul,

    y_pred_health
):

    soc_term = (
        PhysicsLossWeights.SOC_WEIGHT
        *
        soc_loss(
            y_true_soc,
            y_pred_soc
        )
    )

    soh_term = (
        PhysicsLossWeights.SOH_WEIGHT
        *
        soh_loss(
            y_true_soh,
            y_pred_soh
        )
    )

    rul_term = (
        PhysicsLossWeights.RUL_WEIGHT
        *
        rul_loss(
            y_true_rul,
            y_pred_rul
        )
    )

    monotonic_term = (
        PhysicsLossWeights.MONOTONIC_WEIGHT
        *
        monotonic_soh_penalty(
            y_pred_soh
        )
    )

    bounds_term = (
        PhysicsLossWeights.BOUNDS_WEIGHT
        *
        (
            soc_bounds_penalty(
                y_pred_soc
            )
            +
            soh_bounds_penalty(
                y_pred_soh
            )
        )
    )

    health_term = (
        PhysicsLossWeights.HEALTH_WEIGHT
        *
        health_index_penalty(
            y_pred_health,
            y_pred_soh
        )
    )

    total = (
        soc_term
        +
        soh_term
        +
        rul_term
        +
        monotonic_term
        +
        bounds_term
        +
        health_term
    )

    return total


# ============================================================
# INDIVIDUAL KERAS LOSSES
# ============================================================

class SOHLoss(
    tf.keras.losses.Loss
):

    def call(
        self,
        y_true,
        y_pred
    ):

        mse = tf.reduce_mean(
            tf.square(
                y_true - y_pred
            )
        )

        bounds = (
            soh_bounds_penalty(
                y_pred
            )
        )

        return mse + (
            0.05 * bounds
        )


class SOCLoss(
    tf.keras.losses.Loss
):

    def call(
        self,
        y_true,
        y_pred
    ):

        mae = tf.reduce_mean(
            tf.abs(
                y_true - y_pred
            )
        )

        bounds = (
            soc_bounds_penalty(
                y_pred
            )
        )

        return mae + (
            0.05 * bounds
        )


class RULLoss(
    tf.keras.losses.Loss
):

    def call(
        self,
        y_true,
        y_pred
    ):

        return tf.reduce_mean(
            tf.abs(
                y_true - y_pred
            )
        )


# ============================================================
# LOSS DICTIONARY
# ============================================================

def get_loss_dictionary():

    return {

        "soc_output":
            SOCLoss(),

        "soh_output":
            SOHLoss(),

        "rul_output":
            RULLoss(),

        "capacity_output":
            "mse",

        "health_output":
            "mse"
    }


# ============================================================
# LOSS WEIGHTS
# ============================================================

def get_loss_weights():

    return {

        "soc_output": 1.0,

        "soh_output": 1.0,

        "rul_output": 1.0,

        "capacity_output": 0.5,

        "health_output": 0.5
    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    y_true = tf.constant(
        [[80.0],
         [70.0]]
    )

    y_pred = tf.constant(
        [[78.0],
         [72.0]]
    )

    print(
        "SOC LOSS:",
        soc_loss(
            y_true,
            y_pred
        ).numpy()
    )

    print(
        "SOH LOSS:",
        soh_loss(
            y_true,
            y_pred
        ).numpy()
    )

    print(
        "RUL LOSS:",
        rul_loss(
            y_true,
            y_pred
        ).numpy()
    )