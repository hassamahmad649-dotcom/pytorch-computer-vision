"""Saved CNN se predictions aur confusion matrix."""
import matplotlib.pyplot as plt
import torch
from mlxtend.plotting import plot_confusion_matrix
from torchmetrics import ConfusionMatrix

from data_setup import create_dataloaders
from models import FashionMNISTModelV2


def main():
    _, test_data, _, test_loader = create_dataloaders()
    class_names = test_data.classes

    model = FashionMNISTModelV2(1, 10, len(class_names))
    model.load_state_dict(torch.load("models/cnn_model.pth", map_location="cpu"))
    model.eval()

    with torch.inference_mode():
        preds = torch.cat([model(X).argmax(dim=1) for X, _ in test_loader])

    plt.figure(figsize=(9, 9))
    for i, idx in enumerate(torch.randperm(len(test_data))[:9].tolist()):
        image, label = test_data[idx]
        plt.subplot(3, 3, i + 1)
        plt.imshow(image.squeeze(), cmap="gray")
        color = "g" if preds[idx] == label else "r"
        plt.title(f"Pred: {class_names[preds[idx]]} | True: {class_names[label]}", fontsize=8, color=color)
        plt.axis("off")

    matrix = ConfusionMatrix(task="multiclass", num_classes=len(class_names))(preds, test_data.targets)
    plot_confusion_matrix(conf_mat=matrix.numpy(), class_names=class_names, figsize=(10, 7))
    plt.show()


if __name__ == "__main__":
    main()