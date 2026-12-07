"""Train Model 3: Hybrid CNN-LSTM for Speech Emotion Recognition using TensorFlow/Keras."""
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

from preprocessing import EMOTIONS
from train_cnn import load_dataset_tensors


def build_cnn_lstm_model(input_shape, num_classes=len(EMOTIONS)):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv1D(64, kernel_size=5, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.25),

        layers.Conv1D(128, kernel_size=3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.25),

        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.30),
        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    base = Path(__file__).resolve().parent
    X, y, speakers = load_dataset_tensors(base / "datasets")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(gss.split(X, y, groups=speakers))

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}

    model = build_cnn_lstm_model(input_shape=X_train.shape[1:])
    save_path = base / "saved_models" / "cnn_lstm_emotion_model.keras"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    cbs = [
        callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
        callbacks.ModelCheckpoint(str(save_path), monitor="val_loss", save_best_only=True),
    ]
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=16,
        class_weight=class_weight,
        callbacks=cbs,
    )


if __name__ == "__main__":
    main()
