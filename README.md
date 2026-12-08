# CIFAR-10 Image Classification with a CNN + Activation Function Comparison (CNN-KNN Hybrid)

This project has two parts:
1. **Baseline CNN:** a convolutional neural network (TensorFlow/Keras) that classifies 32×32 color images from CIFAR-10 into 10 classes.
2. **CNN-KNN Hybrid:** the same CNN is trained with 9 different activation functions, used as a **feature extractor**, and its features are classified with **KNN** (scikit-learn) to compare the activations.

## Overview
CIFAR-10 has 60,000 color images (50,000 for training and 10,000 for testing). The images are 32×32 pixels and fall into 10 classes.

**Classes:** airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

## Project Structure
```
.
├── cnn_cifar10.py          # Part 1: baseline CNN (rename to match your file)
├── cnn_knn_activation.py   # Part 2: activation comparison with KNN (rename to match your file)
├── results.png             # Activation comparison chart
├── requirements.txt
└── README.md
```

## Requirements
- Python 3.9+
- TensorFlow 2.x
- scikit-learn
- pandas, numpy, matplotlib

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib
```

## Usage
```bash
python cnn_cifar10.py           # Part 1
python cnn_knn_activation.py    # Part 2
```
CIFAR-10 downloads automatically on the first run. Both scripts also run in Google Colab (GPU optional).

---

## Part 1: Baseline CNN

### Workflow
1. Import the libraries.
2. Load CIFAR-10 with `datasets.cifar10.load_data()`.
3. Normalize pixel values to the range [0, 1].
4. Define the class names.
5. Plot the first 25 training images with their labels.
6. Build the CNN and print the model summary.
7. Compile the model.
8. Train for 10 epochs, using the test set for validation.
9. Evaluate on the test set.
10. Plot training and validation accuracy and loss.

### Model Architecture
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

### Training Configuration
- Optimizer: Adam
- Loss: `SparseCategoricalCrossentropy(from_logits=True)`
- Metrics: accuracy
- Epochs: 10
- Validation data: CIFAR-10 test set

### Results
Test accuracy after 10 epochs: **[your number]%**

---

## Part 2: Activation Function Comparison (CNN-KNN Hybrid)

### How it works
1. Build the same CNN, but every hidden layer uses the chosen activation (SELU uses `lecun_normal` initialization).
2. Name the 64-unit Dense layer `features` and train the CNN.
3. Remove the last layer and take the 64-value output of `features` as a feature vector.
4. Train a KNN classifier (`K = 5`) on these features.
5. Compare CNN accuracy and KNN accuracy for every activation.

```
Image → Conv2D → Pool → Conv2D → Pool → Conv2D → Flatten → Dense(64, "features") → KNN → Class
```

**Activations tested:** ReLU, Sigmoid, Tanh, Softmax, LeakyReLU, ELU, SELU, Swish, Linear

### Setup
- Dataset: CIFAR-10 subset (for faster training)
- Optimizer: Adam
- KNN: `n_neighbors = 5`

### Results
| Rank | Activation | CNN Accuracy (%) | KNN Accuracy (%) |
|---|---|---|---|
| 1 | SELU | 50.6 | **51.2** |
| 2 | Tanh | 47.3 | 48.2 |
| 3 | ELU | 46.7 | 47.3 |
| 4 | Linear | 49.8 | 46.4 |
| 5 | LeakyReLU | 46.2 | 45.2 |
| 6 | ReLU | 43.1 | 41.6 |
| 7 | Swish | 44.8 | 38.5 |
| 8 | Softmax | 11.2 | 27.9 |
| 9 | Sigmoid | 27.6 | 25.4 |

The chart is saved as `results.png`.

### Conclusion
1. **SELU** gave the best KNN accuracy (51.2%), followed by Tanh (48.2%) and ELU (47.3%). Their self-normalizing / negative-value behaviour produced cleaner features.
2. **Sigmoid** and **Softmax** performed worst in hidden layers due to vanishing gradients and squashed outputs.
3. With Softmax, the CNN was near random (11.2%), but KNN still reached 27.9%, showing KNN can extract useful information even from weak features.
4. For good activations, CNN and KNN accuracy are close, so the CNN features are well suited for KNN.
5. Because of the small subset and few epochs, ReLU and Linear behaved differently from theory; longer training is expected to favour the ReLU family.

---

## Notes and Limitations
- The test set doubles as the validation set. For a stricter evaluation, split a separate validation set from the training data.
- Training accuracy may climb above validation accuracy over time, a sign of overfitting.
- The loss plot's y-axis is capped at 1, so higher loss values won't show.
- Part 2 uses a data subset and few epochs, so results can change by 1-2% between runs.

## Possible Improvements
- Add data augmentation (random flips, rotations, zoom).
- Add Dropout and BatchNormalization layers.
- Use early stopping and learning-rate scheduling.
- Try deeper architectures or transfer learning (ResNet, MobileNet).
- Add a confusion matrix and per-class metrics.
- Run Part 2 on the full dataset with more epochs and tune K in KNN.
- Save and load the trained model with `model.save()`.

## License
MIT License. Change this to match your project.

## Acknowledgements
- CIFAR-10 dataset by Alex Krizhevsky
- TensorFlow/Keras, scikit-learn
