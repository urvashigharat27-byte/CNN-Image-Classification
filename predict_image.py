"""Classify a user-provided image using the trained CNN.
Usage: python predict_image.py path/to/image.jpg
Images are resized to 32x32, matching CIFAR-10 input dimensions.
"""

import sys
import numpy as np
import tensorflow as tf
from PIL import Image

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

def main():
    if len(sys.argv) < 2:
        print("Usage: python predict_image.py path/to/image.jpg")
        return

    model = tf.keras.models.load_model("cnn_image_classifier.keras")
    image = Image.open(sys.argv[1]).convert("RGB").resize((32, 32))
    image_array = np.array(image, dtype="float32") / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    probabilities = model.predict(image_array, verbose=0)[0]
    best_index = int(np.argmax(probabilities))
    print(f"Prediction: {CLASS_NAMES[best_index]}")
    print(f"Confidence: {probabilities[best_index] * 100:.2f}%")

if __name__ == "__main__":
    main()
