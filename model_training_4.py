import os
import math
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers

BASE = "C:/Users/vadit/OneDrive/23R21A05CB/Desktop/dataprocessing"
OUT  = os.path.join(BASE, "preprocessed_fd004_output")

X_TRAIN_PATH = os.path.join(OUT, "X_train.npy")
Y_TRAIN_PATH = os.path.join(OUT, "y_train.npy")
X_TEST_PATH  = os.path.join(OUT, "X_test.npy")
Y_TEST_PATH  = os.path.join(OUT, "y_test.npy")

MODEL_TYPE = "LSTM"
RANDOM_SEED = 42
BATCH_SIZE = 64
EPOCHS = 60
VALIDATION_SPLIT = 0.2
LEARNING_RATE = 1e-3

NUM_LAYERS = 2
HIDDEN_UNITS = 128
DROPOUT = 0.2
RECURRENT_DROPOUT = 0.0

MODEL_BEST   = os.path.join(OUT, "model_best.h5")
MODEL_FINAL  = os.path.join(OUT, "model_final.h5")
HISTORY_NPY  = os.path.join(OUT, "training_history.npy")
LOSS_PNG     = os.path.join(OUT, "loss_curve.png")
PRED_PNG     = os.path.join(OUT, "val_pred_vs_true.png")
METRICS_TXT  = os.path.join(OUT, "metrics.txt")
VAL_SAVE_X   = os.path.join(OUT, "X_val.npy")
VAL_SAVE_Y   = os.path.join(OUT, "y_val.npy")

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# Load Data
X = np.load(X_TRAIN_PATH)
y = np.load(Y_TRAIN_PATH)
X_test_full = np.load(X_TEST_PATH)
y_test_full = np.load(Y_TEST_PATH)

timesteps = X.shape[1]
n_features = X.shape[2]

# Train/Validation Split
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=VALIDATION_SPLIT,
    random_state=RANDOM_SEED,
    shuffle=True,
)

np.save(VAL_SAVE_X, X_val)
np.save(VAL_SAVE_Y, y_val)

# Model Definition
def build_rul_model(model_type, timesteps, n_features,
                    num_layers, units, dropout, recurrent_dropout):
    inputs = layers.Input(shape=(timesteps, n_features))

    x = inputs
    for i in range(num_layers):
        return_sequences = (i < num_layers - 1)
        if model_type.upper() == "LSTM":
            x = layers.LSTM(units, return_sequences=return_sequences,
                            dropout=dropout, recurrent_dropout=recurrent_dropout)(x)
        else:
            x = layers.GRU(units, return_sequences=return_sequences,
                           dropout=dropout, recurrent_dropout=recurrent_dropout)(x)

    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.1)(x)
    outputs = layers.Dense(1, activation="linear")(x)

    return models.Model(inputs, outputs)

model = build_rul_model(
    MODEL_TYPE, timesteps, n_features,
    NUM_LAYERS, HIDDEN_UNITS, DROPOUT, RECURRENT_DROPOUT
)

model.compile(
    optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="mse",
    metrics=["mae"],
)

# Callbacks
early_stop = callbacks.EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True,
)

checkpoint = callbacks.ModelCheckpoint(
    MODEL_BEST,
    monitor="val_loss",
    save_best_only=True,
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=4,
    min_lr=1e-6,
)

# Training
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop, checkpoint, reduce_lr],
    verbose=2,
)

np.save(HISTORY_NPY, history.history)
model.save(MODEL_FINAL)

# Loss Curves
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title(f"{MODEL_TYPE} Loss Curve")
plt.grid(True)
plt.savefig(LOSS_PNG, dpi=150)
plt.close()

# Evaluation
y_val_pred = model.predict(X_val).reshape(-1)
val_rmse = math.sqrt(mean_squared_error(y_val, y_val_pred))
val_mae = mean_absolute_error(y_val, y_val_pred)

y_test_pred = model.predict(X_test_full).reshape(-1)
test_rmse = math.sqrt(mean_squared_error(y_test_full, y_test_pred))
test_mae = mean_absolute_error(y_test_full, y_test_pred)

with open(METRICS_TXT, "w") as f:
    f.write(f"Validation RMSE: {val_rmse:.6f}\n")
    f.write(f"Validation MAE : {val_mae:.6f}\n")
    f.write(f"Test RMSE      : {test_rmse:.6f}\n")
    f.write(f"Test MAE       : {test_mae:.6f}\n")
# Predicted vs Actual (Validation)
n_points = min(1000, len(y_val))
rng = np.random.default_rng(seed=RANDOM_SEED)
idx = rng.choice(len(y_val), size=n_points, replace=False)

plt.figure(figsize=(7, 6))
plt.scatter(y_val[idx], y_val_pred[idx], s=8, alpha=0.5)
min_val = min(y_val.min(), y_val_pred.min())
max_val = max(y_val.max(), y_val_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], "r--")
plt.xlabel("Actual RUL")
plt.ylabel("Predicted RUL")
plt.title("Pred vs Actual (Validation)")
plt.grid(True)
plt.savefig(PRED_PNG, dpi=150)
plt.close()
