import argparse
import copy
import json
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import SqueezeNetReplication, count_parameters, model_size_mb

SEED = 42
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

RECIPE_CONFIGS = {
    "modern": {"optimizer": "adamw", "lr": 1e-3, "label_smoothing": 0.1},
    "paper": {"optimizer": "sgd", "lr": 0.04, "momentum": 0.9, "label_smoothing": 0.0},
}


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_dataloaders(data_dir: str, image_size: int = 160, batch_size: int = 64, num_workers: int = 2):
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val") if os.path.isdir(os.path.join(data_dir, "val")) else os.path.join(data_dir, "test")

    resize_size = int(image_size * 1.15)
    train_tfms = transforms.Compose([
        transforms.Resize(resize_size),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_tfms = transforms.Compose([
        transforms.Resize(resize_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_ds = datasets.ImageFolder(train_dir, transform=train_tfms)
    val_ds = datasets.ImageFolder(val_dir, transform=val_tfms)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader, train_ds.classes


def _topk_correct_batch(logits: torch.Tensor, labels: torch.Tensor, k: int = 5):
    k_eff = max(1, min(k, logits.size(1)))
    top1 = (logits.argmax(dim=1) == labels).sum().item()
    _, pred = logits.topk(k_eff, dim=1, largest=True, sorted=True)
    topk = pred.eq(labels.view(-1, 1).expand_as(pred)).any(dim=1).sum().item()
    return top1, topk


def run_one_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()

    total_loss, top1_correct, top5_correct, total = 0.0, 0, 0, 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            b1, b5 = _topk_correct_batch(logits, labels, k=5)
            top1_correct += b1
            top5_correct += b5
            total += labels.size(0)

    return total_loss / total, top1_correct / total, top5_correct / total


def train_model_with_recipe(model, train_loader, val_loader, device, run_name, out_dir, recipe="modern", epochs=40, weight_decay=1e-4):
    cfg = RECIPE_CONFIGS[recipe]
    run_dir = os.path.join(out_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.0))
    if cfg["optimizer"] == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        optimizer = optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg.get("momentum", 0.9), weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda e: max(0.0, 1.0 - (e / max(1, epochs))))

    best_acc = 0.0
    best_state = None
    history = {"train_loss": [], "train_acc": [], "train_top5_acc": [], "val_loss": [], "val_acc": [], "val_top5_acc": [], "lr": []}

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        current_lr = optimizer.param_groups[0]["lr"]
        tr_loss, tr_acc, tr_top5 = run_one_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc, va_top5 = run_one_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["train_top5_acc"].append(tr_top5)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["val_top5_acc"].append(va_top5)
        history["lr"].append(current_lr)

        if va_acc > best_acc:
            best_acc = va_acc
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, os.path.join(run_dir, "best.pt"))

        print(f"Epoch [{epoch:02d}/{epochs}] LR {current_lr:.6f} | Train Top-1 {tr_acc*100:.2f}% | Val Top-1 {va_acc*100:.2f}% | {time.time()-t0:.1f}s")

    torch.save(model.state_dict(), os.path.join(run_dir, "last.pt"))
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, best_acc


def collect_preds(model, loader, device):
    model.eval()
    ys, ps = [], []
    top1_correct, top5_correct, total = 0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            ys.extend(labels.cpu().numpy().tolist())
            ps.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())
            b1, b5 = _topk_correct_batch(logits, labels, k=5)
            top1_correct += b1
            top5_correct += b5
            total += labels.size(0)
    return np.array(ys), np.array(ps), top1_correct / total, top5_correct / total


def main():
    parser = argparse.ArgumentParser(description="SqueezeNet 2x2 Factorial Replication")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to ImageNette dataset directory")
    parser.add_argument("--out_dir", type=str, default="./squeezenet_outputs")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--image_size", type=int, default=160)
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    train_loader, val_loader, classes = get_dataloaders(args.data_dir, args.image_size, args.batch_size)

    experiments = [
        ("vanilla", False, "paper"),
        ("bypass", True, "paper"),
        ("vanilla", False, "modern"),
        ("bypass", True, "modern"),
    ]

    summary = {"runs": {}}
    for arch_name, use_bypass, recipe_name in experiments:
        run_key = f"{arch_name}_{recipe_name}"
        model = SqueezeNetReplication(num_classes=len(classes), bypass=use_bypass, dropout_p=0.5).to(device)
        model, history, best_acc = train_model_with_recipe(model, train_loader, val_loader, device, run_key, args.out_dir, recipe=recipe_name, epochs=args.epochs)
        y_true, y_pred, top1_acc, top5_acc = collect_preds(model, val_loader, device)
        rep = classification_report(y_true, y_pred, target_names=classes, output_dict=True)

        summary["runs"][run_key] = {
            "architecture": arch_name,
            "recipe": recipe_name,
            "accuracy": top1_acc,
            "top5_accuracy": top5_acc,
            "macro_f1": rep["macro avg"]["f1-score"],
            "params": count_parameters(model),
            "size_mb": model_size_mb(model, os.path.join(args.out_dir, f"tmp_{run_key}.pt")),
        }

    with open(os.path.join(args.out_dir, "summary_4way.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
