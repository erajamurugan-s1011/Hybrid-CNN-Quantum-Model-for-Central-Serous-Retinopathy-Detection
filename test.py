# =========================
# 1. IMPORTS
# =========================
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import kagglehub

from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

# =========================
# 2. LOAD MODEL
# =========================
MODEL_PATH = "CSR_vs_NORMAL_model.h5"

if not os.path.exists(MODEL_PATH):
    print("❌ Model not found!")
    exit()

model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model Loaded")

CLASS_NAMES = ["CSR", "NORMAL"]

# =========================
# 3. SINGLE IMAGE PREDICTION
# =========================
img_path = "test_image.jpg"   # 🔥 change this if needed

if os.path.exists(img_path):

    img = image.load_img(img_path, target_size=(224,224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)

    pred_class = CLASS_NAMES[np.argmax(preds)]
    confidence = np.max(preds) * 100

    plt.imshow(img)
    plt.title(f"{pred_class} ({confidence:.2f}%)")
    plt.axis("off")
    plt.show()

    print("\n🧠 Prediction:", pred_class)
    print(f"📊 Confidence: {confidence:.2f}%")

else:
    print("⚠️ test_image.jpg not found, skipping single image test")

# =========================
# 4. LOAD DATASET (AUTO FIX)
# =========================
print("\n⬇️ Loading dataset...")

root_path = kagglehub.dataset_download("obulisainaren/retinal-oct-c8")

BASE_DIR = os.path.join(root_path, "RetinalOCT_Dataset", "RetinalOCT_Dataset")
TEST_DIR = os.path.join(BASE_DIR, "test")

print("✅ Test Directory:", TEST_DIR)

if not os.path.exists(TEST_DIR):
    print("❌ Test directory not found!")
    exit()

# =========================
# 5. DATA GENERATOR
# =========================
test_datagen = ImageDataGenerator(rescale=1./255)

test_gen = test_datagen.flow_from_directory(
    TEST_DIR,
    classes=["CSR", "NORMAL"],
    target_size=(224,224),
    batch_size=32,
    class_mode="categorical",
    shuffle=False
)

# =========================
# 6. PREDICTIONS
# =========================
y_true = test_gen.classes
y_pred_probs = model.predict(test_gen)
y_pred = np.argmax(y_pred_probs, axis=1)

# =========================
# 7. CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(5,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# =========================
# 8. CLASSIFICATION REPORT
# =========================
print("\n📄 Classification Report:\n")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

# =========================
# 9. ROC CURVE
# =========================
fpr, tpr, _ = roc_curve(y_true, y_pred_probs[:,1])
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

print(f"\n🎯 AUC Score: {roc_auc:.4f}")