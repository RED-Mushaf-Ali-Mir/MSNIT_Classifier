# MNIST Digit Classifier: Fully Connected vs CNN

Two PyTorch models trained on the same handwritten digits with the same settings, to see what convolutions actually add.

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)

## Results

| Model | Parameters | Final training loss | Test accuracy |
|---|---:|---:|---:|
| Fully connected | 203,530 | 0.146 | 95.75% |
| **CNN** | 211,078 | 0.030 | **98.75%** |

With almost the same number of parameters, the CNN makes about 70% fewer mistakes on the 10,000 test images (125 instead of 425).

![Training loss per epoch for both models](docs/images/training-loss.png)

These are single runs. I did not repeat them with other random seeds.

## The two models

**Fully connected**

```
28×28 image → flatten (784) → Linear 256 → ReLU → Linear 10
```

**CNN**

```
1×28×28 → Conv 3×3 (32) → ReLU → MaxPool → Conv 3×3 (60) → ReLU → MaxPool
        → flatten (1500) → Linear 128 → ReLU → Linear 10
```

The fully connected model treats every pixel as unrelated to its neighbours. The CNN reuses small filters across the whole image, so it can recognise the same stroke wherever it appears.

## Training setup

| Setting | Value |
|---|---|
| Data | MNIST, 60,000 training and 10,000 test images |
| Optimizer | SGD, learning rate 0.01, weight decay 1e-4 |
| Loss | Cross-entropy |
| Batch size | 32 |
| Epochs | 15 |

## Example prediction

<img src="docs/images/prediction.png" alt="A test digit with the CNN's predicted label and confidence" width="280">

## Run it

```bash
git clone https://github.com/RED-Mushaf-Ali-Mir/MSNIT_Classifier.git
cd MSNIT_Classifier
pip install torch torchvision matplotlib numpy jupyter
jupyter notebook "notebooks/FullyConnectedCNN(MNIST_Dataset).ipynb"
```

The notebook downloads MNIST on the first run and uses a GPU if there is one. The last cells install `mitdeeplearning`, only to draw the prediction image.

## Author

**Mushaf Ali Mir** · [GitHub](https://github.com/RED-Mushaf-Ali-Mir) · [Portfolio](https://red-mushaf-ali-mir.github.io)
