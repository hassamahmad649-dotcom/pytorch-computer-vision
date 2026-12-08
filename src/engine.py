"""Training aur testing ke functions."""
import torch


def accuracy_fn(y_true, y_pred) -> float:
    return torch.eq(y_true, y_pred).sum().item() / len(y_pred) * 100


def train_step(model, data_loader, loss_fn, optimizer, device):
    model.train()
    total_loss, total_acc = 0.0, 0.0
    for X, y in data_loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        loss = loss_fn(logits, y)
        total_loss += loss.item()
        total_acc += accuracy_fn(y, logits.argmax(dim=1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"Train loss: {total_loss / len(data_loader):.5f} | Train acc: {total_acc / len(data_loader):.2f}%")


def eval_model(model, data_loader, loss_fn, device) -> dict:
    model.eval()
    total_loss, total_acc = 0.0, 0.0
    with torch.inference_mode():
        for X, y in data_loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            total_loss += loss_fn(logits, y).item()
            total_acc += accuracy_fn(y, logits.argmax(dim=1))
    return {
        "model_name": model.__class__.__name__,
        "model_loss": total_loss / len(data_loader),
        "model_acc": total_acc / len(data_loader),
    }