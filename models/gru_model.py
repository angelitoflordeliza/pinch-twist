from tensorflow import keras
from tensorflow.keras import layers


def build_gru_model(input_shape=(30, 63), num_classes=4):
    """
    GRU classifier for hand landmark sequences.

    Input shape:
        (sequence_length, features) = (30, 63)

    Output:
        Softmax over gesture classes
    """
    inputs = keras.Input(shape=input_shape, name="landmark_sequence")

    x = layers.GRU(64, return_sequences=True, name="gru_1")(inputs)
    x = layers.Dropout(0.2, name="dropout_1")(x)

    x = layers.GRU(32, return_sequences=False, name="gru_2")(x)
    x = layers.Dropout(0.2, name="dropout_2")(x)

    x = layers.Dense(32, activation="relu", name="dense_1")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probs")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="gru_gesture_classifier")
    return model