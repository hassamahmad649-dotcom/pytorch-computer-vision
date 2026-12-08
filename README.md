# PyTorch Computer Vision: FashionMNIST Classification

Image classification with PyTorch on the **FashionMNIST** dataset, from a simple linear baseline to a Convolutional Neural Network (CNN). Based on [Learn PyTorch: 03. PyTorch Computer Vision](https://www.learnpytorch.io/03_pytorch_computer_vision/) by Zero to Mastery.

## Objective

Train a model that looks at a 28x28 grayscale image of a clothing item and predicts which of 10 classes it belongs to.

## Dataset

| Property | Value |
|---|---|
| Training images | 60,000 |
| Test images | 10,000 |
| Image shape | `[1, 28, 28]` (channels, height, width) |
| Classes | 10 |

**Classes:** T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot

The dataset is downloaded automatically through `torchvision.datasets.FashionMNIST`.

## Models

| Model | Architecture | Purpose |
|---|---|---|
| `model_0` | Flatten + Linear layers | Baseline |
| `model_1` | Linear layers + ReLU | Test the effect of non-linearity |
| `model_2` | TinyVGG (CNN) | Learn spatial features from images |

## Workflow

1. Load and visualize the data
2. Create batches with `DataLoader` (batch size 32)
3. Build a baseline model
4. Write reusable training and testing loops
5. Train and compare all three models
6. Evaluate predictions with a confusion matrix
7. Save and reload the best model

## Setup

**Requirements:** Python 3.10+, [uv](https://docs.astral.sh/uv/), VS Code with the Python and Jupyter extensions.

Run these inside the project folder:

```bash
uv venv
uv pip install torch torchvision matplotlib pandas tqdm torchmetrics mlxtend ipykernel
```

Activate the environment:

```bash
# Windows (PowerShell)
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

## Usage

1. Open the project folder in VS Code.
2. Open the notebook (`.ipynb`).
3. Click **Select Kernel** and choose the `.venv` environment.
4. Run the cells from top to bottom.

A GPU is optional. The code can pick the device automatically:

```python
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
```

## Results

Fill this in after training:

| Model | Test Loss | Test Accuracy | Training Time |
|---|---|---|---|
| `model_0` (Baseline) | - | - | - |
| `model_1` (Non-linear) | - | - | - |
| `model_2` (CNN) | - | - | - |

## What I Learned

- How images are represented as tensors
- Training in mini-batches
- How convolution and max pooling layers work
- Comparing models by loss, accuracy and training time

## Credits

Course material by [Daniel Bourke / Zero to Mastery](https://github.com/mrdbourke/pytorch-deep-learning).
