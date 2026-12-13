# CNN Image Classification Project

A beginner-friendly Convolutional Neural Network (CNN) project using Python and TensorFlow/Keras to classify images into 10 categories from the CIFAR-10 dataset.

## Classes
Airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

## Project files
- `main.py` — loads CIFAR-10, builds and trains the CNN, evaluates it, and saves charts and predictions.
- `predict_image.py` — predicts a class for an image supplied by the user.
- `requirements.txt` — Python dependencies.
- `outputs/` — training charts and sample predictions are generated here after running.

## Requirements
- Python 3.10 or 3.11 recommended
- Internet connection for the first CIFAR-10 dataset download
- CPU or compatible GPU; training is faster on a GPU

## Setup (Windows)
Open Command Prompt or terminal in this project folder:

```bash
python -m venv venv
venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

The first run downloads CIFAR-10 automatically. Training may take several minutes or longer depending on your computer.

## Predict an image
After training finishes, run:

```bash
python predict_image.py sample_image.jpg
```

The image is resized to 32x32 pixels. This model was trained on CIFAR-10, so predictions on unrelated or high-resolution real-world photos may be less accurate.

## CNN workflow
1. Load CIFAR-10 image dataset.
2. Normalize image pixel values from 0–255 to 0–1.
3. Pass images through convolution, batch normalization, pooling, and dropout layers.
4. Flatten feature maps and use dense layers to classify into 10 classes.
5. Train using Adam optimizer and sparse categorical cross-entropy.
6. Evaluate on test data and save model and plots.

## Output files
- `cnn_image_classifier.keras` — trained model
- `outputs/accuracy.png` — accuracy curve
- `outputs/loss.png` — loss curve
- `outputs/sample_predictions.png` — example model predictions
