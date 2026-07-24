
import os
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(ROOT, "dataset", "train")
VAL_DIR   = os.path.join(ROOT, "dataset", "val")
MODEL_DIR = os.path.join(ROOT, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

IMG_SIZE   = (224, 224)
BATCH_SIZE = 32
EPOCHS     = 8

print("TensorFlow:", tf.__version__)
print("GPUs available:", tf.config.list_physical_devices("GPU") or "none (using CPU)")

# ---- Data pipelines with augmentation ----
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    label_mode="binary", shuffle=True, seed=42,
    class_names=["no_fire", "fire"],   # index 1 = fire
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    label_mode="binary", shuffle=False,
    class_names=["no_fire", "fire"],
)

aug = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomBrightness(0.15),
], name="augmentation")

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.map(lambda x, y: (aug(x, training=True), y)).prefetch(AUTOTUNE)
val_ds   = val_ds.prefetch(AUTOTUNE)

# ---- Model: MobileNetV2 backbone + small head ----
base = MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
base.trainable = False  # freeze for first pass

inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = layers.Lambda(preprocess_input)(inputs)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)
model = models.Model(inputs, outputs)

model.compile(
    optimizer=optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
model.summary()

cb = [
    callbacks.ModelCheckpoint(
        os.path.join(MODEL_DIR, "fire_cnn.keras"),
        monitor="val_accuracy", save_best_only=True, verbose=1,
    ),
    callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
]

history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=cb)

# ---- Plot training curves ----
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="train")
plt.plot(history.history["val_accuracy"], label="val")
plt.title("Accuracy"); plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="train")
plt.plot(history.history["val_loss"], label="val")
plt.title("Loss"); plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "training_history.png"), dpi=120)
print(f"\nSaved model to {os.path.join(MODEL_DIR, 'fire_cnn.keras')}")
print(f"Saved training curves to {os.path.join(MODEL_DIR, 'training_history.png')}")
