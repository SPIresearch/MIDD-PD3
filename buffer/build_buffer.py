import argparse
from pathlib import Path

import medmnist
import torch
import torch.nn as nn
from medmnist import INFO
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

from utils import GSAM, ParamDiffAug, diff_augment, get_network, seed_everything


def load_data(dataset, covid_root):
    if dataset == "pathmnist":
        info = INFO["pathmnist"]
        data_class = getattr(medmnist, info["python_class"])
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        train_set = data_class(split="train", transform=transform, download=True)
        return train_set, info["n_channels"], len(info["label"]), (28, 28)

    transform = transforms.Compose([
        transforms.Resize((112, 112)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    train_set = ImageFolder(str(Path(covid_root) / "train"), transform=transform)
    if len(train_set.classes) != 4:
        raise ValueError(f"COVID19-CXR requires 4 classes, found {len(train_set.classes)}: {train_set.classes}")
    return train_set, 3, 4, (112, 112)


def output_name(dataset, method):
    return {
        ("pathmnist", "mtt"): "PathMnist_MTT",
        ("pathmnist", "ftd"): "PathMnist_FTD",
        ("covid19_cxr", "mtt"): "Covid_MTT",
        ("covid19_cxr", "ftd"): "Covid_FTD",
    }[(dataset, method)]


def snapshot(model):
    return [p.detach().cpu().clone() for p in model.parameters()]


def save_buffer(buffer, directory):
    if not buffer:
        return
    index = 0
    while (directory / f"replay_buffer_{index}.pt").exists():
        index += 1
    path = directory / f"replay_buffer_{index}.pt"
    torch.save(buffer, path)
    print(f"Saving {path}")


def train_epoch(model, loader, criterion, optimizer, method, device, use_dsa, strategy, dsa_param):
    model.train()
    loss_sum = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.float().to(device, non_blocking=True)
        labels = labels.long().to(device, non_blocking=True).view(-1)

        if use_dsa:
            images = diff_augment(images, strategy, dsa_param)

        if method == "ftd":
            logits, loss = optimizer.step_batch(criterion, images, labels)
        else:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        n = labels.numel()
        loss_sum += float(loss.item()) * n
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += n

    return loss_sum / total, correct / total


def main(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set, channel, num_classes, im_size = load_data(args.dataset, args.covid_root)
    loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.workers > 0,
    )

    name = args.buffer_name or output_name(args.dataset, args.method)
    directory = Path(args.buffer_path) / name / "ConvNet"
    directory.mkdir(parents=True, exist_ok=True)

    criterion = nn.CrossEntropyLoss().to(device)
    dsa_param = ParamDiffAug()
    trajectories = []

    print(vars(args))
    print(f"train={len(train_set)} classes={num_classes} output={directory}")

    for expert in range(args.num_experts):
        model = get_network(channel, num_classes, im_size).to(device)
        base_optimizer = torch.optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
        optimizer = (
            GSAM(
                model.parameters(),
                base_optimizer,
                model,
                alpha=args.alpha,
                rho=args.rho,
                adaptive=args.adaptive,
            )
            if args.method == "ftd"
            else base_optimizer
        )

        trajectory = [snapshot(model)]

        for epoch in range(args.epochs):
            loss, acc = train_epoch(
                model,
                loader,
                criterion,
                optimizer,
                args.method,
                device,
                not args.no_dsa,
                args.dsa_strategy,
                dsa_param,
            )
            trajectory.append(snapshot(model))
            print(
                f"Expert {expert + 1:03d}/{args.num_experts:03d} "
                f"Epoch {epoch + 1:03d}/{args.epochs:03d} "
                f"Loss {loss:.6f} Acc {acc:.4f}"
            )

        trajectories.append(trajectory)

        if len(trajectories) == args.save_interval:
            save_buffer(trajectories, directory)
            trajectories = []

        del model

    save_buffer(trajectories, directory)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["pathmnist", "covid19_cxr"], required=True)
    parser.add_argument("--method", choices=["mtt", "ftd"], required=True)
    parser.add_argument("--num_experts", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--momentum", type=float, default=0.0)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--save_interval", type=int, default=10)
    parser.add_argument("--rho", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--adaptive", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no_dsa", action="store_true")
    parser.add_argument("--dsa_strategy", default="color_crop_cutout_flip_scale_rotate")
    parser.add_argument("--covid_root", default="./covid_data")
    parser.add_argument("--buffer_path", default="./buffers")
    parser.add_argument("--buffer_name", default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
