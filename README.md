# CIFAR-10 Image Classification with a CNN (TensorFlow/Keras)

A convolutional neural network that classifies 32×32 color images from the CIFAR-10 dataset into 10 classes. It is built with TensorFlow/Keras and trained for 10 epochs.

## Overview

CIFAR-10 has 60,000 color images (50,000 for training and 10,000 for testing). The images are 32×32 pixels and fall into 10 classes. This project loads the data, normalizes it, visualizes samples, trains a small CNN, and plots the accuracy and loss curves.

**Classes:** airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

## Project Structure

```
.
├── cnn_cifar10.py      # Main script (rename to match your file)
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.9+
- TensorFlow 2.x
- Matplotlib

Install them with:

```bash
pip install tensorflow matplotlib
```

## Usage

```bash
python cnn_cifar10.py
```

The script downloads CIFAR-10 automatically on the first run.

## Workflow

1. Import the libraries.
2. Load CIFAR-10 with `datasets.cifar10.load_data()`.
3. Normalize pixel values to the range.[0][1]
4. Define the class names.
5. Plot the first 25 training images with their labels.
6. Build the CNN.
7. Print the model summary.
8. Compile the model.
9. Train the model for 10 epochs, using the test set for validation.
10. Evaluate the model on the test set.
11. Plot training and validation accuracy and loss.

## Model Architecture

| Layer | Details |
|---|---|
| Input | 32×32×3 |
| Conv2D | 32 filters, 3×3, ReLU |
| MaxPooling2D | 2×2 |
| Conv2D | 64 filters, 3×3, ReLU |
| MaxPooling2D | 2×2 |
| Conv2D | 64 filters, 3×3, ReLU |
| Flatten | n/a |
| Dense | 64 units, ReLU |
| Dense | 10 units (logits) |

## Training Configuration

- **Optimizer:** Adam
- **Loss:** `SparseCategoricalCrossentropy(from_logits=True)`
- **Metrics:** accuracy
- **Epochs:** 10
- **Validation data:** CIFAR-10 test set

## Results

A model like this typically reaches about 68–72% test accuracy after 10 epochs. This is a general expectation, not a measured result, so replace it with your own numbers:

| Metric | Value |
|---|---|
| Test accuracy | _your result_ |
| Test loss | _your result_ |

Add your accuracy and loss plots here, for example `![Training curves](images/curves.png)`.

## Notes and Limitations

- The test set doubles as the validation set. For a stricter evaluation, split a separate validation set from the training data.
- Training accuracy may climb above validation accuracy over time, which is a sign of overfitting.
- The loss plot's y-axis is capped at 1, so higher loss values won't show.

## Possible Improvements

- Add data augmentation (random flips, rotations, zoom).
- Add Dropout and BatchNormalization layers.
- Use early stopping and learning-rate scheduling.
- Try deeper architectures or transfer learning, such as ResNet or MobileNet.
- Add a confusion matrix and per-class metrics.
- Save and load the trained model with `model.save()`.

## License

MIT License. Change this to match your project.

## Acknowledgements

- [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html) by Alex Krizhevsky
- TensorFlow/Keras
