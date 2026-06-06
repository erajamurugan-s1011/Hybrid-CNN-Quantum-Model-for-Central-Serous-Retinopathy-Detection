# =========================
# 1. IMPORTS
# =========================
import os
import sys
import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image

# =========================
# 2. CONFIG
# =========================
MODEL_PATH = "CSR_vs_NORMAL_model.h5"
IMG_SIZE = (224, 224)
CLASS_NAMES = ["CSR", "NORMAL"]
LAST_CONV_LAYER = "block5_conv3"  # VGG16

# =========================
# 3. LOAD MODEL
# =========================
if not os.path.exists(MODEL_PATH):
    print("❌ Model not found!")
    sys.exit()

model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model Loaded")

# =========================
# 4. GRAD-CAM FUNCTION
# =========================
def make_gradcam_heatmap(img_array):

    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[model.get_layer(LAST_CONV_LAYER).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        class_idx = tf.argmax(predictions[0])
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()

# =========================
# 5. PREDICT + HEATMAP
# =========================
def predict_image(img_path):

    if not os.path.exists(img_path):
        print("❌ Image not found:", img_path)
        return

    # Load image
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    preds = model.predict(img_array)
    pred_class = CLASS_NAMES[np.argmax(preds)]
    confidence = np.max(preds) * 100

    # Heatmap
    heatmap = make_gradcam_heatmap(img_array)

    heatmap = cv2.resize(heatmap, IMG_SIZE)
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # Original
    original = cv2.imread(img_path)
    original = cv2.resize(original, IMG_SIZE)

    # Overlay
    superimposed = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

    # Save
    cv2.imwrite("output_heatmap.jpg", superimposed)

    # Display
    plt.figure(figsize=(10,5))

    plt.subplot(1,2,1)
    plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1,2,2)
    plt.imshow(cv2.cvtColor(superimposed, cv2.COLOR_BGR2RGB))
    plt.title(f"{pred_class} ({confidence:.2f}%)")
    plt.axis("off")

    plt.show()

    print("\n🧠 Prediction:", pred_class)
    print(f"📊 Confidence: {confidence:.2f}%")
    print("💾 Heatmap saved as output_heatmap.jpg")

# =========================
# 6. MAIN
# =========================
if __name__ == "__main__":

    print("\n🔍 OCT CSR Detection + Heatmap")

    if len(sys.argv) > 1:
        img_path = sys.argv[1]
    else:
        img_path = input("Enter image path: ")

    predict_image(img_path)