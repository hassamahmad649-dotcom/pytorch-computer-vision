"""Teeno models train karo, compare karo, best CNN save karo."""
from pathlib import Path
from timeit import default_timer as timer

import pandas as pd
import torch
from torch import nn
from tqdm.auto import tqdm

from data_setup import create_dataloaders
from engine import eval_model, train_step
from models import FashionMNISTModelV0, FashionMNISTModelV1, FashionMNISTModelV2

EPOCHS = 3
HIDDEN_UNITS = 10
LEARNING_RATE = 0.1


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    train_data, _, train_loader, test_loader = create_dataloaders()
    num_classes = len(train_data.classes)
    loss_fn = nn.CrossEntropyLoss()
    results = []

    for model_class, input_shape in [
        (FashionMNISTModelV0, 28 * 28),
        (FashionMNISTModelV1, 28 * 28),
        (FashionMNISTModelV2, 1),  # CNN ko color channels chahiye
    ]:
        torch.manual_seed(42)
        model = model_class(input_shape, HIDDEN_UNITS, num_classes).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)

        print(f"\n=== {model_class.__name__} ===")
        start = timer()
        for _ in tqdm(range(EPOCHS)):
            train_step(model, train_loader, loss_fn, optimizer, device)
        train_time = timer() - start

        result = eval_model(model, test_loader, loss_fn, device)
        result["training_time"] = train_time
        results.append(result)

    print("\n", pd.DataFrame(results).to_string(index=False))

    # Loop ke baad `model` CNN (V2) hai
    Path("models").mkdir(exist_ok=True)
    torch.save(model.state_dict(), "models/cnn_model.pth")
    print("Model saved: models/cnn_model.pth")


if __name__ == "__main__":
    main()