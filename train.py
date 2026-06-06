# =========================
# 1. IMPORTS
# =========================
import os
import numpy as np
import pandas as pd
import tensorflow as tf
import kagglehub

from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Concatenate, Lambda
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split

# =========================
# 2. GPU CHECK
# =========================
print("GPU:", tf.config.list_physical_devices('GPU'))

# =========================
# 3. PCB BLOCK
# =========================
def PCB_block(feature_map, num_patches=4):

    h = feature_map.shape[1]
    patch_h = h // num_patches

    outputs = []

    for i in range(num_patches):
        patch = Lambda(
            lambda x, i=i: x[:, i*patch_h:(i+1)*patch_h, :, :]
        )(feature_map)

        x = GlobalAveragePooling2D()(patch)
        outputs.append(x)

    return Concatenate()(outputs)

# =========================
# 4. LOAD DATASET
# =========================
print("⬇️ Downloading dataset...")
root_path = kagglehub.dataset_download("obulisainaren/retinal-oct-c8")

BASE_DIR = os.path.join(root_path, "RetinalOCT_Dataset", "RetinalOCT_Dataset")
TRAIN_DIR = os.path.join(BASE_DIR, "train")

TARGET_CLASSES = ["CSR", "NORMAL"]

filepaths = []
labels = []

for cls in TARGET_CLASSES:
    class_path = os.path.join(TRAIN_DIR, cls)
    for img in os.listdir(class_path):
        filepaths.append(os.path.join(class_path, img))
        labels.append(cls)

df = pd.DataFrame({
    "filename": filepaths,
    "class": labels
})

print("\n📊 Class Distribution:")
print(df["class"].value_counts())

# =========================
# 5. PARAMETERS
# =========================
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10

# =========================
# 6. TRAIN / VALID SPLIT
# =========================
train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["class"],
    random_state=42
)

print("\n📊 Train size:", len(train_df))
print("📊 Validation size:", len(val_df))

# =========================
# 7. DATA GENERATORS
# =========================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    shear_range=0.1,
    width_shift_range=0.05,
    height_shift_range=0.05,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_dataframe(
    train_df,
    x_col="filename",
    y_col="class",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

val_gen = val_datagen.flow_from_dataframe(
    val_df,
    x_col="filename",
    y_col="class",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

# =========================
# 8. CALLBACKS
# =========================
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.3,
    patience=2,
    min_lr=1e-6
)

# =========================
# 9. MODEL (VGG16 + PCB)
# =========================
base_model = VGG16(
    weights="imagenet",
    include_top=False,
    input_shape=(224,224,3)
)

# Fine-tune last layers
for layer in base_model.layers[:-6]:
    layer.trainable = False
for layer in base_model.layers[-6:]:
    layer.trainable = True

# PCB
x = PCB_block(base_model.output, num_patches=4)

# Classifier
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)

x = Dense(64, activation="relu")(x)
x = Dropout(0.3)(x)

output = Dense(2, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

# =========================
# 10. COMPILE
# =========================
model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=["accuracy"]
)

model.summary()

# =========================
# 11. TRAIN
# =========================
model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# =========================
# 12. EVALUATE
# =========================
scores = model.evaluate(val_gen, verbose=0)
print(f"\n✅ Validation Accuracy: {scores[1]*100:.2f}%")

# =========================
# 13. SAVE MODEL
# =========================
model.save("CSR_vs_NORMAL_model.h5")
print("✅ Model saved successfully!")