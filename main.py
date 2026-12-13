"""
CNN Image Classification Project
Dataset: CIFAR-10 (downloaded automatically by Keras on first run)
Run: python main.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

# Reproducibility
tf.random.set_seed(42)
np.random.seed(42)

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

def load_dataset():
    """Load CIFAR-10 and normalize pixel values to 0..1."""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    y_train = y_train.flatten()
    y_test = y_test.flatten()
    return (x_train, y_train), (x_test, y_test)

def build_model():
    """Create a compact convolutional neural network."""
    model = models.Sequential([
        layers.Input(shape=(32, 32, 3)),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def plot_training(history):
    """Save accuracy and loss charts."""
    os.makedirs("outputs", exist_ok=True)

    plt.figure()
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Model Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig("outputs/accuracy.png")
    plt.close()

    plt.figure()
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig("outputs/loss.png")
    plt.close()

def show_sample_predictions(model, x_test, y_test):
    """Save a grid of example test images with predicted labels."""
    predictions = model.predict(x_test[:12], verbose=0)
    plt.figure(figsize=(12, 6))
    for i in range(12):
        plt.subplot(3, 4, i + 1)
        plt.imshow(x_test[i])
        predicted = CLASS_NAMES[int(np.argmax(predictions[i]))]
        actual = CLASS_NAMES[int(y_test[i])]
        plt.title(f"Pred: {predicted}\nActual: {actual}", fontsize=9)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig("outputs/sample_predictions.png")
    plt.close()

def main():
    print("Loading CIFAR-10 dataset...")
    (x_train, y_train), (x_test, y_test) = load_dataset()

    print("Building CNN model...")
    model = build_model()
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            "cnn_image_classifier.keras",
            monitor="val_accuracy",
            save_best_only=True
        )
    ]

    print("Training model. This may take some time...")
    history = model.fit(
        x_train, y_train,
        epochs=10,
        batch_size=64,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1
    )

    print("Evaluating model on test data...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

    model.save("cnn_image_classifier.keras")
    plot_training(history)
    show_sample_predictions(model, x_test, y_test)
    print("\nDone! Model and charts are saved.")
    print("Model: cnn_image_classifier.keras")
    print("Charts: outputs/accuracy.png, outputs/loss.png, outputs/sample_predictions.png")

if __name__ == "__main__":
    main()
