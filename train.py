import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm

from optimizers import Lion, SmoothLion


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_resnet18_cifar(num_classes: int):
    """适配 32x32 输入的 ResNet-18"""
    model = models.resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def get_dataloaders(dataset_name: str, batch_size: int, num_workers: int):
    if dataset_name == "cifar10":
        mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        ds_cls, num_classes = datasets.CIFAR10, 10
    else:
        mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
        ds_cls, num_classes = datasets.CIFAR100, 100

    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = ds_cls(root="./data", train=True, download=True, transform=train_tf)
    test_ds = ds_cls(root="./data", train=False, download=True, transform=test_tf)

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)
    return train_loader, test_loader, num_classes


def build_optimizer(args, params):
    if args.opt == "sgd":
        return torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=args.wd)
    elif args.opt == "adamw":
        return torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    elif args.opt == "lion":
        return Lion(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=args.wd)
    elif args.opt == "smooth_lion":
        return SmoothLion(params, lr=args.lr, betas=(0.9, 0.99),
                          weight_decay=args.wd, alpha=args.alpha)
    raise ValueError(f"Unknown optimizer: {args.opt}")


def get_optimizer_state_mb(optimizer) -> float:
    total_bytes = 0
    for state in optimizer.state.values():
        for v in state.values():
            if isinstance(v, torch.Tensor):
                total_bytes += v.numel() * v.element_size()
    return total_bytes / (1024 ** 2)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        out = model(x)
        loss = criterion(out, y)
        total_loss += loss.item() * y.size(0)
        correct += (out.argmax(dim=1) == y).sum().item()
        total += y.size(0)
    return total_loss / total, 100.0 * correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--opt", type=str, required=True,
                        choices=["sgd", "adamw", "lion", "smooth_lion"])
    parser.add_argument("--dataset", type=str, default="cifar10",
                        choices=["cifar10", "cifar100"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs("results", exist_ok=True)
    run_name = args.tag if args.tag else f"{args.dataset}_{args.opt}_lr{args.lr}_wd{args.wd}"
    if args.opt == "smooth_lion" and not args.tag:
        run_name += f"_a{args.alpha}"

    train_loader, test_loader, num_classes = get_dataloaders(
        args.dataset, args.batch_size, args.num_workers
    )
    model = build_resnet18_cifar(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(args, model.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history = []
    best_acc = 0.0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_start = time.time()
        batch_losses = []
        correct, total = 0, 0

        pbar = tqdm(train_loader, desc=f"[{run_name}] Ep {epoch}/{args.epochs}", leave=False)
        for x, y in pbar:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            batch_losses.append(loss.item())
            correct += (out.argmax(dim=1) == y).sum().item()
            total += y.size(0)

        scheduler.step()
        ep_time = time.time() - ep_start
        train_loss = float(np.mean(batch_losses))
        batch_loss_std = float(np.std(batch_losses))
        train_acc = 100.0 * correct / total
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        best_acc = max(best_acc, test_acc)

        history.append({
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_loss,
            "batch_loss_std": batch_loss_std,
            "train_acc": train_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "epoch_time_sec": ep_time,
        })
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"Ep {epoch:3d} | Train Loss: {train_loss:.4f} (std {batch_loss_std:.4f}) "
                  f"| Test Acc: {test_acc:.2f}% | Best: {best_acc:.2f}% | {ep_time:.1f}s")

    total_time = time.time() - t_start
    peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0
    opt_state_mb = get_optimizer_state_mb(optimizer)
    late_window = history[-min(10, len(history)):]
    late_loss_std = float(np.mean([h["batch_loss_std"] for h in late_window]))

    df = pd.DataFrame(history)
    df.to_csv(f"results/{run_name}_history.csv", index=False)

    summary = {
        "run_name": run_name,
        "config": vars(args),
        "best_test_acc": round(best_acc, 2),
        "final_test_acc": round(history[-1]["test_acc"], 2),
        "final_train_loss": round(history[-1]["train_loss"], 4),
        "late_loss_std": round(late_loss_std, 4),
        "opt_state_mb": round(opt_state_mb, 2),
        "peak_mem_mb": round(peak_mem_mb, 1),
        "total_time_sec": round(total_time, 1),
    }
    with open(f"results/{run_name}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== Finished ===", json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()