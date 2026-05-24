import os
import numpy as np
import cv2
from matplotlib import pyplot as plt
from tensorflow.keras.applications import MobileNetV2, ResNet50
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess

# ── Parameters ────────────────────────────────────────────────────────────────
IMG_SIZE   = (224, 224)
BATCH_SIZE = 32
EPOCHS     = 10
TRAIN_DIR  = "data/animals"   # folder structure: data/animals/<class>/*.jpg


# ── Feature extraction + keypoint visualisation (ResNet50) ────────────────────
resnet_model = ResNet50(weights="imagenet", include_top=False,
                        input_shape=(224, 224, 3))

def visualize_noseprint(image_path: str) -> None:
    """
    Display original image, Canny edge map, and ORB keypoints side by side.
    Also prints the ResNet50 feature-map shape for the image.
    """
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: could not load image at {image_path}")
        return

    # ResNet50 feature extraction
    image_rgb    = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_resized = cv2.resize(image_rgb, IMG_SIZE)
    img_array    = resnet_preprocess(np.expand_dims(image_resized, axis=0))
    features     = resnet_model.predict(img_array)
    print(f"ResNet50 feature map shape: {features.shape}")   # (1, 7, 7, 2048)

    # OpenCV preprocessing pipeline
    gray    = cv2.equalizeHist(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges   = cv2.Canny(blurred, 100, 200)

    # ORB keypoint detection
    orb = cv2.ORB_create()
    keypoints, _ = orb.detectAndCompute(edges, None)
    image_kp = cv2.drawKeypoints(image, keypoints, None,
                                 color=(0, 255, 0),
                                 flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)

    # Plot
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1); plt.imshow(image_rgb);                    plt.title("Original");          plt.axis("off")
    plt.subplot(1, 3, 2); plt.imshow(edges, cmap="gray");           plt.title("Canny Edges");        plt.axis("off")
    plt.subplot(1, 3, 3); plt.imshow(cv2.cvtColor(image_kp, cv2.COLOR_BGR2RGB)); plt.title("ORB Keypoints"); plt.axis("off")
    plt.tight_layout()
    plt.show()


# ── Model definition (MobileNetV2 transfer learning) ─────────────────────────
def build_model(num_classes: int) -> Model:
    """
    MobileNetV2 backbone (ImageNet weights, frozen) with a custom
    classification head for noseprint identity recognition.
    """
    base_model = MobileNetV2(weights="imagenet", include_top=False,
                             input_shape=(224, 224, 3))
    for layer in base_model.layers:
        layer.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation="relu")(x)
    predictions = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# ── Data generators ───────────────────────────────────────────────────────────
def get_generators(train_dir: str):
    datagen = ImageDataGenerator(
        preprocessing_function=mobilenet_preprocess,
        validation_split=0.2
    )
    train_gen = datagen.flow_from_directory(
        train_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", subset="training"
    )
    val_gen = datagen.flow_from_directory(
        train_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", subset="validation"
    )
    return train_gen, val_gen


# ── Training ──────────────────────────────────────────────────────────────────
def train(train_dir: str = TRAIN_DIR, save_path: str = "animal_nose_classifier.h5"):
    train_gen, val_gen = get_generators(train_dir)
    num_classes = len(train_gen.class_indices)
    print(f"Training on {num_classes} classes: {list(train_gen.class_indices.keys())}")

    model = build_model(num_classes)
    model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        steps_per_epoch=train_gen.samples // BATCH_SIZE,
        validation_steps=val_gen.samples // BATCH_SIZE
    )
    model.save(save_path)
    print(f"Model saved to {save_path}")
    return model, train_gen.class_indices


# ── Inference ─────────────────────────────────────────────────────────────────
def predict_animal_nose(image_path: str,
                        model_path: str = "animal_nose_classifier.h5",
                        class_indices: dict = None) -> str | None:
    """
    Load the saved model and predict the animal class for a noseprint image.
    """
    model = load_model(model_path)

    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: could not load image at {image_path}")
        return None

    img_rgb     = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, IMG_SIZE)
    img_array   = mobilenet_preprocess(np.expand_dims(img_resized, axis=0))

    preds           = model.predict(img_array)
    predicted_idx   = int(np.argmax(preds))

    # Reverse class_indices if provided
    label_map     = {v: k for k, v in class_indices.items()} if class_indices else {}
    predicted_label = label_map.get(predicted_idx, str(predicted_idx))

    print(f"Predicted animal class: {predicted_label} "
          f"(confidence: {preds[0][predicted_idx]:.2%})")

    # Show result
    plt.imshow(img_rgb)
    plt.title(f"Predicted: {predicted_label}")
    plt.axis("off")
    plt.show()

    return predicted_label


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 1. Visualise a sample noseprint
    sample_image = "data/animals/DOG/noseprint.jpeg"
    if os.path.exists(sample_image):
        visualize_noseprint(sample_image)

    # 2. Train
    model, class_indices = train()

    # 3. Predict
    predict_animal_nose(sample_image, class_indices=class_indices)
