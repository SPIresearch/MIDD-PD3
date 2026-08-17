
import argparse
import csv
import math
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
sys.path.append("../")
import random
import medmnist
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from medmnist import INFO
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm import tqdm
from reparam_module import ReparamModule
from utils.utils_baseline import get_eval_pool, get_network, get_time
EVAL_DSA = True

def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

class TensorDataset(Dataset):
    def __init__(self, images: torch.Tensor, labels: torch.Tensor):
        self.images = images.detach().float()
        self.labels = labels.detach().long()

    def __getitem__(self, index):
        return self.images[index], self.labels[index]

    def __len__(self):
        return self.images.shape[0]

class ParamDiffAug:
    def __init__(self):
        self.aug_mode = "S"
        self.prob_flip = 0.5
        self.ratio_scale = 1.2
        self.ratio_rotate = 15.0
        self.ratio_crop_pad = 0.125
        self.ratio_cutout = 0.5
        self.brightness = 1.0
        self.saturation = 2.0
        self.contrast = 0.5
        self.latestseed = -1
        self.batchmode = False

def set_seed_diffaug(param: ParamDiffAug) -> None:
    if param.latestseed == -1:
        return
    torch.random.manual_seed(param.latestseed)
    param.latestseed += 1

def rand_scale(x, param):
    ratio = param.ratio_scale
    batch = x.shape[0]
    set_seed_diffaug(param)
    sx = torch.rand(batch, device=x.device, dtype=x.dtype) * (
        ratio - 1.0 / ratio
    ) + 1.0 / ratio
    set_seed_diffaug(param)
    sy = torch.rand(batch, device=x.device, dtype=x.dtype) * (
        ratio - 1.0 / ratio
    ) + 1.0 / ratio

    theta = torch.zeros(batch, 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = sx
    theta[:, 1, 1] = sy
    if param.batchmode:
        theta[:] = theta[0]
    grid = F.affine_grid(theta, x.shape, align_corners=True)
    return F.grid_sample(x, grid, align_corners=True)

def rand_rotate(x, param):
    batch = x.shape[0]
    set_seed_diffaug(param)
    angle = (
        (torch.rand(batch, device=x.device, dtype=x.dtype) - 0.5)
        * 2.0
        * param.ratio_rotate
        / 180.0
        * math.pi
    )
    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)

    theta = torch.zeros(batch, 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    if param.batchmode:
        theta[:] = theta[0]
    grid = F.affine_grid(theta, x.shape, align_corners=True)
    return F.grid_sample(x, grid, align_corners=True)

def rand_flip(x, param):
    set_seed_diffaug(param)
    randf = torch.rand(x.size(0), 1, 1, 1, device=x.device)
    if param.batchmode:
        randf[:] = randf[0]
    return torch.where(randf < param.prob_flip, x.flip(3), x)

def rand_brightness(x, param):
    set_seed_diffaug(param)
    randb = torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device)
    if param.batchmode:
        randb[:] = randb[0]
    return x + (randb - 0.5) * param.brightness

def rand_saturation(x, param):
    x_mean = x.mean(dim=1, keepdim=True)
    set_seed_diffaug(param)
    rands = torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device)
    if param.batchmode:
        rands[:] = rands[0]
    return (x - x_mean) * (rands * param.saturation) + x_mean

def rand_contrast(x, param):
    x_mean = x.mean(dim=(1, 2, 3), keepdim=True)
    set_seed_diffaug(param)
    randc = torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device)
    if param.batchmode:
        randc[:] = randc[0]
    return (x - x_mean) * (randc + param.contrast) + x_mean

def rand_crop(x, param):
    shift_x = int(x.size(2) * param.ratio_crop_pad + 0.5)
    shift_y = int(x.size(3) * param.ratio_crop_pad + 0.5)
    set_seed_diffaug(param)
    tx = torch.randint(-shift_x, shift_x + 1, (x.size(0), 1, 1), device=x.device)
    set_seed_diffaug(param)
    ty = torch.randint(-shift_y, shift_y + 1, (x.size(0), 1, 1), device=x.device)

    grid_batch, grid_x, grid_y = torch.meshgrid(
        torch.arange(x.size(0), dtype=torch.long, device=x.device),
        torch.arange(x.size(2), dtype=torch.long, device=x.device),
        torch.arange(x.size(3), dtype=torch.long, device=x.device),
        indexing="ij",
    )
    grid_x = torch.clamp(grid_x + tx + 1, 0, x.size(2) + 1)
    grid_y = torch.clamp(grid_y + ty + 1, 0, x.size(3) + 1)
    x_pad = F.pad(x, (1, 1, 1, 1))
    return x_pad.permute(0, 2, 3, 1).contiguous()[grid_batch, grid_x, grid_y].permute(0, 3, 1, 2)

def rand_cutout(x, param):
    cut_h = int(x.size(2) * param.ratio_cutout + 0.5)
    cut_w = int(x.size(3) * param.ratio_cutout + 0.5)
    set_seed_diffaug(param)
    ox = torch.randint(0, x.size(2) + (1 - cut_h % 2), (x.size(0), 1, 1), device=x.device)
    set_seed_diffaug(param)
    oy = torch.randint(0, x.size(3) + (1 - cut_w % 2), (x.size(0), 1, 1), device=x.device)

    grid_batch, grid_x, grid_y = torch.meshgrid(
        torch.arange(x.size(0), dtype=torch.long, device=x.device),
        torch.arange(cut_h, dtype=torch.long, device=x.device),
        torch.arange(cut_w, dtype=torch.long, device=x.device),
        indexing="ij",
    )
    grid_x = torch.clamp(grid_x + ox - cut_h // 2, 0, x.size(2) - 1)
    grid_y = torch.clamp(grid_y + oy - cut_w // 2, 0, x.size(3) - 1)
    mask = torch.ones(x.size(0), x.size(2), x.size(3), dtype=x.dtype, device=x.device)
    mask[grid_batch, grid_x, grid_y] = 0
    return x * mask.unsqueeze(1)

AUGMENT_FNS = {
    "color": [rand_brightness, rand_saturation, rand_contrast],
    "crop": [rand_crop],
    "cutout": [rand_cutout],
    "flip": [rand_flip],
    "scale": [rand_scale],
    "rotate": [rand_rotate],
}

def diff_augment(x, strategy="", seed=-1, param=None):
    if not strategy or strategy.lower() == "none":
        return x
    if param is None:
        param = ParamDiffAug()

    param.batchmode = seed != -1
    param.latestseed = seed
    policies = strategy.split("_")

    if param.aug_mode == "M":
        for policy in policies:
            for fn in AUGMENT_FNS[policy]:
                x = fn(x, param)
    elif param.aug_mode == "S":
        set_seed_diffaug(param)
        policy = policies[torch.randint(0, len(policies), (1,)).item()]
        for fn in AUGMENT_FNS[policy]:
            x = fn(x, param)
    else:
        raise ValueError(f"Unknown augmentation mode: {param.aug_mode}")

    return x.contiguous()

def run_epoch_gpu(
    images: torch.Tensor,
    labels: torch.Tensor,
    net,
    optimizer,
    criterion,
    args,
    aug: bool,
):
    net.train()
    n = labels.numel()
    permutation = torch.randperm(n, device=images.device)

    loss_sum = 0.0
    correct = 0
    for start_idx in range(0, n, args.batch_train):
        idx = permutation[start_idx : start_idx + args.batch_train]
        batch_images = images[idx]
        batch_labels = labels[idx]

        if aug and args.dsa:
            batch_images = diff_augment(
                batch_images, args.dsa_strategy, param=args.eval_dsa_param
            )

        logits = net(batch_images)
        loss = criterion(logits, batch_labels)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        batch_n = batch_labels.numel()
        loss_sum += loss.item() * batch_n
        correct += (logits.argmax(dim=-1) == batch_labels).sum().item()

    return loss_sum / n, correct / n

def compute_classification_metrics(y_true, probabilities, num_classes):
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    y_pred = probabilities.argmax(axis=1)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "sensitivity_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
    }

    labels = np.arange(num_classes)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    specificities = []
    total = cm.sum()
    for class_idx in range(num_classes):
        tp = cm[class_idx, class_idx]
        fn = cm[class_idx, :].sum() - tp
        fp = cm[:, class_idx].sum() - tp
        tn = total - tp - fn - fp
        denom = tn + fp
        specificities.append(float(tn / denom) if denom > 0 else np.nan)
    metrics["specificity_macro"] = float(np.nanmean(specificities))

    try:
        if num_classes == 2:
            metrics["auc_macro"] = float(
                roc_auc_score(y_true, probabilities[:, 1])
            )
        else:
            metrics["auc_macro"] = float(
                roc_auc_score(
                    y_true,
                    probabilities,
                    labels=labels,
                    multi_class="ovr",
                    average="macro",
                )
            )
    except ValueError:
        metrics["auc_macro"] = float("nan")

    return metrics

def evaluate_synset(
    it_eval,
    net,
    images_train,
    labels_train,
    test_images,
    test_labels,
    args,
    num_classes,
):
    net = net.to(args.device)
    images_train = images_train.to(args.device, non_blocking=True)
    labels_train = labels_train.to(args.device, non_blocking=True)

    lr = float(args.lr_net)
    epochs = int(args.epoch_eval_train)
    optimizer = torch.optim.SGD(
        net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4
    )
    criterion = nn.CrossEntropyLoss().to(args.device)

    start_time = time.time()
    loss_train = float("nan")
    acc_train = float("nan")

    for epoch_idx in tqdm(range(epochs)):
        loss_train, acc_train = run_epoch_gpu(
            images_train,
            labels_train,
            net,
            optimizer,
            criterion,
            args,
            aug=args.eval_dsa,
        )
        if epoch_idx + 1 == epochs // 2:
            lr *= 0.1
            for group in optimizer.param_groups:
                group["lr"] = lr

    net.eval()
    probs = []
    with torch.inference_mode():
        n_test = test_labels.numel()
        for start_idx in range(0, n_test, args.batch_train):
            end_idx = start_idx + args.batch_train
            logits = net(test_images[start_idx:end_idx])
            probs.append(torch.softmax(logits, dim=1))

    probabilities = torch.cat(probs, dim=0).float().cpu().numpy()
    y_true = test_labels.cpu().numpy()
    metrics = compute_classification_metrics(y_true, probabilities, num_classes)

    time_train = time.time() - start_time
    print(
        "%s Evaluate_%02d: epoch = %04d train time = %d s "
        "train loss = %.6f train acc = %.4f, test acc = %.4f"
        % (
            get_time(),
            it_eval,
            epochs,
            int(time_train),
            loss_train,
            acc_train,
            metrics["accuracy"],
        )
    )
    return metrics

def build_tensor_dataset(dataset, num_classes):
    images = []
    labels = []
    indices_class = [[] for _ in range(num_classes)]

    for index in tqdm(range(len(dataset))):
        image, label = dataset[index]
        label = int(torch.as_tensor(label).item())
        images.append(image.unsqueeze(0))
        labels.append(label)
        indices_class[label].append(index)

    return (
        torch.cat(images, dim=0).cpu(),
        torch.tensor(labels, dtype=torch.long),
        indices_class,
    )

def flatten_expert_trajectory_cpu(trajectory):
    if isinstance(trajectory, torch.Tensor):
        matrix = trajectory.detach().cpu()
        if matrix.ndim != 2:
            raise ValueError("Flattened expert trajectory must be 2-D.")
        return matrix.contiguous()

    rows = []
    for snapshot in trajectory:
        rows.append(
            torch.cat(
                [parameter.detach().reshape(-1).cpu() for parameter in snapshot],
                dim=0,
            )
        )
    return torch.stack(rows, dim=0).contiguous()

def prepare_expert_buffer_for_speed(buffer):
    return [flatten_expert_trajectory_cpu(trajectory) for trajectory in buffer]

def load_expert_file_for_speed(path, args):
    buffer = torch.load(path, map_location="cpu")
    if args.max_experts is not None:
        buffer = buffer[: args.max_experts]
    buffer = prepare_expert_buffer_for_speed(buffer)
    random.shuffle(buffer)
    return buffer

def load_expert_buffer(args):
    expert_dir = os.path.join(args.buffer_path, args.dataset, args.model)

    if args.load_all:
        buffer = []
        file_index = 0
        while os.path.exists(
            os.path.join(expert_dir, f"replay_buffer_{file_index}.pt")
        ):
            path = os.path.join(expert_dir, f"replay_buffer_{file_index}.pt")
            file_buffer = torch.load(path, map_location="cpu")
            buffer.extend(file_buffer)
            file_index += 1
        if not buffer:
            raise FileNotFoundError(f"No expert buffers found in {expert_dir}")
        if args.max_experts is not None:
            buffer = buffer[: args.max_experts]
        buffer = prepare_expert_buffer_for_speed(buffer)
        random.shuffle(buffer)
        return {"load_all": True, "buffer": buffer}

    expert_files = []
    file_index = 0
    while os.path.exists(
        os.path.join(expert_dir, f"replay_buffer_{file_index}.pt")
    ):
        expert_files.append(
            os.path.join(expert_dir, f"replay_buffer_{file_index}.pt")
        )
        file_index += 1
    if not expert_files:
        raise FileNotFoundError(f"No expert buffers found in {expert_dir}")

    random.shuffle(expert_files)
    if args.max_files is not None:
        expert_files = expert_files[: args.max_files]

    print("loading file {}".format(expert_files[0]))
    buffer = load_expert_file_for_speed(expert_files[0], args)
    return {
        "load_all": False,
        "expert_files": expert_files,
        "file_idx": 0,
        "expert_idx": 0,
        "buffer": buffer,
    }

def next_expert_trajectory(state, args):
    if state["load_all"]:
        return state["buffer"][np.random.randint(0, len(state["buffer"]))]

    trajectory = state["buffer"][state["expert_idx"]]
    state["expert_idx"] += 1
    if state["expert_idx"] == len(state["buffer"]):
        state["expert_idx"] = 0
        state["file_idx"] = (state["file_idx"] + 1) % len(state["expert_files"])
        if state["file_idx"] == 0:
            random.shuffle(state["expert_files"])
        print("loading file {}".format(state["expert_files"][state["file_idx"]]))
        state["buffer"] = load_expert_file_for_speed(
            state["expert_files"][state["file_idx"]], args
        )
    return trajectory

def graph_storage_context(args):
    if (
        args.enable_graph_offload
        and args.device == "cuda"
        and hasattr(torch.autograd, "graph")
        and hasattr(torch.autograd.graph, "save_on_cpu")
        and not args.distributed
    ):
        return torch.autograd.graph.save_on_cpu(
            pin_memory=args.graph_offload_pin_memory
        )
    return nullcontext()

def maybe_empty_cuda_cache(args, iteration):
    if (
        torch.cuda.is_available()
        and args.cache_clear_interval > 0
        and (iteration + 1) % args.cache_clear_interval == 0
    ):
        torch.cuda.empty_cache()

def build_dde_indices(num_classes: int, ipc: int, device):
    if ipc < 2 or ipc % 2 != 0:
        raise ValueError("PD^3 DDE requires an even ipc >= 2 (paper settings: ipc=2 or 10).")

    half = ipc // 2
    foundation_by_class = []
    complement_by_class = []
    for class_id in range(num_classes):
        start = class_id * ipc
        foundation_by_class.append(
            torch.arange(start, start + half, dtype=torch.long, device=device)
        )
        complement_by_class.append(
            torch.arange(start + half, start + ipc, dtype=torch.long, device=device)
        )

    complement_all = torch.cat(complement_by_class)
    return foundation_by_class, complement_by_class, complement_all

def gaussian_rbf_kernel(
    x: torch.Tensor,
    y: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    if sigma <= 0:
        raise ValueError("mmd_sigma must be positive.")

    x = x.flatten(start_dim=1)
    y = y.flatten(start_dim=1)

    x_sq = (x * x).sum(dim=1, keepdim=True)
    y_sq = (y * y).sum(dim=1, keepdim=True)
    dist_sq = (x_sq - 2.0 * x @ y.t() + y_sq.t()).clamp_min(0.0)

    return torch.exp(-dist_sq / (2.0 * sigma * sigma))

def diversity_enhancing_loss(
    image_syn: torch.Tensor,
    foundation_by_class,
    complement_by_class,
    sigma: float,
) -> torch.Tensor:
    class_losses = []

    for foundation_idx, complement_idx in zip(
        foundation_by_class, complement_by_class
    ):
        foundation = image_syn[foundation_idx]
        complement = image_syn[complement_idx]

        k_fc = gaussian_rbf_kernel(foundation, complement, sigma)
        k_cc = gaussian_rbf_kernel(complement, complement, sigma)
        k_ff = gaussian_rbf_kernel(foundation, foundation, sigma)

        class_loss = (
            2.0 * k_fc.mean()
            - k_cc.mean()
            - k_ff.mean()
        )
        class_losses.append(class_loss)

    return torch.stack(class_losses).mean()

def build_retraining_schedule(total_rounds: int, retraining_frequency: int):
    if retraining_frequency == 0:
        return {}, {}
    if retraining_frequency < 0:
        raise ValueError("retraining_frequency must be >= 0.")
    if retraining_frequency > total_rounds:
        raise ValueError("retraining_frequency cannot exceed total distillation rounds.")

    boundaries = [math.floor(i * total_rounds / retraining_frequency)
                  for i in range(retraining_frequency + 1)]
    midpoint_to_interval = {}
    boundary_to_interval = {}
    for interval_id in range(1, retraining_frequency + 1):
        left = boundaries[interval_id - 1]
        right = boundaries[interval_id]

        if right >= total_rounds:
            continue
        midpoint = math.floor((left + right) / 2)
        midpoint_to_interval[midpoint] = interval_id
        boundary_to_interval[right] = interval_id
    return midpoint_to_interval, boundary_to_interval

def main(args):
    set_random_seed(args.seed)
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.dsa = args.dsa == "True"
    args.eval_dsa = bool(EVAL_DSA)
    args.dsa_param = ParamDiffAug()
    args.eval_dsa_param = ParamDiffAug()
    args.distributed = torch.cuda.device_count() > 1

    data_flag = "pathmnist"
    im_size = (28, 28)
    info = INFO[data_flag]
    channel = info["n_channels"]
    num_classes = len(info["label"])
    data_class = getattr(medmnist, info["python_class"])

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    train_set = data_class(split="train", transform=transform, download=True)
    test_set = data_class(split="test", transform=transform, download=True)

    model_eval_pool = get_eval_pool(args.eval_mode, args.model, args.model)
    print("CUDNN STATUS: {}".format(torch.backends.cudnn.enabled))
    print("Hyper-parameters: \n", args.__dict__)
    print("Evaluation model pool: ", model_eval_pool)

    print("BUILDING DATASET")
    train_images, _, train_indices_class = build_tensor_dataset(train_set, num_classes)
    for class_id in range(num_classes):
        print("class c = %d: %d real images" % (class_id, len(train_indices_class[class_id])))
    for ch in range(channel):
        print(
            "real images channel %d, mean = %.4f, std = %.4f"
            % (ch, torch.mean(train_images[:, ch]), torch.std(train_images[:, ch]))
        )

    print("BUILDING DATASET")
    test_images, test_labels, test_indices_class = build_tensor_dataset(test_set, num_classes)
    for class_id in range(num_classes):
        print("class c = %d: %d real images" % (class_id, len(test_indices_class[class_id])))
    for ch in range(channel):
        print(
            "real images channel %d, mean = %.4f, std = %.4f"
            % (ch, torch.mean(test_images[:, ch]), torch.std(test_images[:, ch]))
        )

    test_images_gpu = test_images.to(args.device, non_blocking=True)
    test_labels_gpu = test_labels.to(args.device, non_blocking=True)

    if args.batch_syn is None:
        args.batch_syn = num_classes * args.ipc

    rng = np.random.RandomState(args.seed)

    def sample_train_images(class_id, n):
        selected = rng.permutation(train_indices_class[class_id])[:n]
        return train_images[selected]

    label_syn = torch.arange(num_classes, device=args.device).repeat_interleave(args.ipc)
    image_syn = torch.randn(
        num_classes * args.ipc,
        channel,
        im_size[0],
        im_size[1],
        dtype=torch.float,
    )
    if args.pix_init == "real":
        print("initialize synthetic data from random real images")
        for class_id in range(num_classes):
            start = class_id * args.ipc
            image_syn[start : start + args.ipc] = sample_train_images(class_id, args.ipc)
    else:
        print("initialize synthetic data from random noise")

    image_syn = image_syn.to(args.device).detach().requires_grad_(True)
    syn_lr = torch.tensor(args.lr_teacher, dtype=torch.float, device=args.device)
    optimizer_img = torch.optim.SGD([image_syn], lr=args.lr_img, momentum=0.5)
    criterion = nn.CrossEntropyLoss().to(args.device)

    foundation_by_class, complement_by_class, complement_all = build_dde_indices(
        num_classes, args.ipc, args.device
    )
    midpoint_to_interval, boundary_to_interval = build_retraining_schedule(
        args.Iteration, args.retraining_frequency
    )
    memory_bank = {}
    k_index_gpu = torch.arange(
        1, args.max_unroll_steps + 1, device=args.device, dtype=torch.float32
    )

    print("%s training begins" % get_time())
    expert_state = load_expert_buffer(args)
    metric_names = (
        "accuracy",
        "auc_macro",
        "f1_macro",
        "sensitivity_macro",
        "specificity_macro",
    )
    eval_points = set(range(0, args.Iteration + 1, args.eval_it))
    eval_points.add(args.Iteration)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_fields = [
        "round",
        "model",
        "run",
        "accuracy",
        "auc_macro",
        "f1_macro",
        "sensitivity_macro",
        "specificity_macro",
    ]
    evaluation_runs_path = output_dir / "evaluation_runs.csv"

    with open(evaluation_runs_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=run_fields)
        writer.writeheader()
        file.flush()
        os.fsync(file.fileno())

    for it in range(args.Iteration + 1):

        interval_id = midpoint_to_interval.get(it)
        if interval_id is not None:
            memory_bank[interval_id] = image_syn[complement_all].detach().clone()

        interval_id = boundary_to_interval.get(it)
        if interval_id is not None and it < args.Iteration:
            if interval_id not in memory_bank:
                raise RuntimeError(f"Missing complement memory for retraining interval {interval_id}.")
            with torch.no_grad():
                image_syn[complement_all].copy_(memory_bank.pop(interval_id))

        if it in eval_points:
            for model_eval in model_eval_pool:
                print(
                    "-------------------------\nEvaluation\n"
                    "model_train = %s, model_eval = %s, iteration = %d"
                    % (args.model, model_eval, it)
                )
                if args.dsa:
                    print("DSA augmentation strategy: \n", args.dsa_strategy)
                    print("DSA augmentation parameters: \n", args.dsa_param.__dict__)
                else:
                    print("DC augmentation parameters: \n", args.dsa)

                print("Evaluation DSA: %s" % ("ON" if args.eval_dsa else "OFF"))

                run_metrics = []
                for run_idx in range(args.num_eval):
                    net_eval = get_network(
                        model_eval, channel, num_classes, im_size
                    ).to(args.device)
                    metrics = evaluate_synset(
                        run_idx,
                        net_eval,
                        image_syn.detach(),
                        label_syn.detach(),
                        test_images_gpu,
                        test_labels_gpu,
                        args,
                        num_classes,
                    )
                    metrics.update(
                        {
                            "round": it,
                            "model": model_eval,
                            "run": run_idx + 1,
                        }
                    )
                    run_metrics.append(metrics)

                    with open(
                        evaluation_runs_path, "a", newline="", encoding="utf-8"
                    ) as file:
                        writer = csv.DictWriter(file, fieldnames=run_fields)
                        writer.writerow({key: metrics[key] for key in run_fields})
                        file.flush()
                        os.fsync(file.fileno())

                    del net_eval

                mean_metrics = {}
                for metric_name in metric_names:
                    values = np.asarray(
                        [row[metric_name] for row in run_metrics], dtype=float
                    )
                    mean_metrics[metric_name] = float(np.nanmean(values))

                print(
                    "Evaluate %d random %s, mean: "
                    "acc = %.4f, auc = %.4f, f1 = %.4f, "
                    "sensitivity = %.4f, specificity = %.4f\n"
                    "-------------------------"
                    % (
                        len(run_metrics),
                        model_eval,
                        mean_metrics["accuracy"],
                        mean_metrics["auc_macro"],
                        mean_metrics["f1_macro"],
                        mean_metrics["sensitivity_macro"],
                        mean_metrics["specificity_macro"],
                    )
                )

        if it == args.Iteration:
            break

        student_net = get_network(
            args.model, channel, num_classes, im_size, dist=False
        ).to(args.device)
        student_net = ReparamModule(student_net)
        if args.distributed:
            student_net = torch.nn.DataParallel(student_net)
        student_net.train()

        expert_trajectory_cpu = next_expert_trajectory(expert_state, args)

        t_idx = min(
            it // args.distill_frequency + 1,
            args.max_unroll_steps,
            expert_trajectory_cpu.shape[0] - 1,
        )

        expert_window = expert_trajectory_cpu[: t_idx + 1].to(
            args.device, non_blocking=True
        )
        starting_params = expert_window[0].detach().clone()
        num_params = starting_params.numel()
        student_params = starting_params.clone().detach().requires_grad_(True)

        batch_chunks = []
        with graph_storage_context(args):
            for _ in range(t_idx):
                if not batch_chunks:
                    permutation = torch.randperm(
                        len(image_syn), device=args.device
                    )
                    batch_chunks = list(
                        torch.split(permutation, args.batch_syn)
                    )
                batch_idx = batch_chunks.pop()
                images = image_syn[batch_idx]
                labels = label_syn[batch_idx]

                if args.dsa and not args.no_aug:
                    images = diff_augment(
                        images, args.dsa_strategy, param=args.dsa_param
                    )

                if args.distributed:
                    forward_params = student_params.unsqueeze(0).expand(
                        torch.cuda.device_count(), -1
                    )
                else:
                    forward_params = student_params

                logits = student_net(images, flat_param=forward_params)
                inner_loss = criterion(logits, labels)
                gradient = torch.autograd.grad(
                    inner_loss, student_params, create_graph=True
                )[0]
                student_params = student_params - syn_lr * gradient

                del (
                    batch_idx,
                    images,
                    labels,
                    forward_params,
                    logits,
                    inner_loss,
                    gradient,
                )

        with torch.no_grad():
            candidates = expert_window[1 : t_idx + 1]
            detached_student = student_params.detach()

            numerator = (
                (candidates - detached_student.unsqueeze(0)) ** 2
            ).sum(dim=1)
            denominator = (
                (candidates - starting_params.unsqueeze(0)) ** 2
            ).sum(dim=1)
            search_scores = numerator / (denominator + args.ksearch_eps)
            search_scores = search_scores - (
                args.ksearch_rho * k_index_gpu[:t_idx] / float(t_idx)
            )

            selected_row = int(torch.argmax(search_scores).item())
            target_params = candidates[selected_row].detach().clone()

        del candidates, detached_student, numerator, denominator
        del search_scores, expert_window, expert_trajectory_cpu

        progressive_loss = F.mse_loss(
            student_params, target_params, reduction="sum"
        )
        reference_distance = F.mse_loss(
            starting_params, target_params, reduction="sum"
        )
        progressive_loss = (progressive_loss / num_params) / (
            reference_distance / num_params + args.ksearch_eps
        )

        diverse_loss = diversity_enhancing_loss(
            image_syn,
            foundation_by_class,
            complement_by_class,
            sigma=args.mmd_sigma,
        )

        total_loss = progressive_loss + args.enhancing_amplitude * diverse_loss

        optimizer_img.zero_grad(set_to_none=True)
        total_loss.backward()
        optimizer_img.step()

        loss_value = total_loss.item()
        if args.log_interval > 0 and it % args.log_interval == 0:
            print(
                "%s iter = %04d, loss = %.4f"
                % (get_time(), it, loss_value)
            )

        del student_net
        del starting_params
        del student_params
        del target_params
        del progressive_loss
        del reference_distance
        del diverse_loss
        del total_loss
        maybe_empty_cuda_cache(args, it)

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", type=str, default="path_model")
    parser.add_argument("--model", type=str, default="ConvNet")
    parser.add_argument("--ipc", type=int, default=2)
    parser.add_argument("--eval_mode", type=str, default="S")

    parser.add_argument("--Iteration", type=int, default=8000)
    parser.add_argument("--distill_frequency", type=int, default=80)
    parser.add_argument("--max_unroll_steps", type=int, default=100)
    parser.add_argument("--retraining_frequency", type=int, default=25)
    parser.add_argument("--enhancing_amplitude", type=float, default=0.1)
    parser.add_argument("--mmd_sigma", type=float, default=1.0)

    parser.add_argument("--lr_img", type=float, default=10.0)
    parser.add_argument("--lr_teacher", type=float, default=0.01)
    parser.add_argument("--lr_net", type=float, default=0.01)
    parser.add_argument("--batch_syn", type=int, default=None)
    parser.add_argument("--batch_train", type=int, default=128)

    parser.add_argument("--num_eval", type=int, default=10)
    parser.add_argument("--eval_it", type=int, default=160)
    parser.add_argument("--epoch_eval_train", type=int, default=1000)

    parser.add_argument("--pix_init", type=str, default="real", choices=("real", "noise"))
    parser.add_argument("--dsa", type=str, default="True", choices=("True", "False"))
    parser.add_argument(
        "--dsa_strategy",
        type=str,
        default="color_crop_cutout_flip_scale_rotate",
    )
    parser.add_argument("--no_aug", action="store_true")

    parser.add_argument(
        "--buffer_path",
        type=str,
        default="../buffer/buffers",
    )
    parser.add_argument("--load_all", action="store_true")
    parser.add_argument("--max_files", type=int, default=None)
    parser.add_argument("--max_experts", type=int, default=None)
    parser.add_argument("--ksearch_rho", type=float, default=0.05)
    parser.add_argument("--ksearch_eps", type=float, default=1e-12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--enable_graph_offload", action="store_true")
    parser.add_argument("--graph_offload_pin_memory", action="store_true")
    parser.add_argument("--cache_clear_interval", type=int, default=0)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--output_dir", type=str, default="./results/path")
    return parser.parse_args()

if __name__ == "__main__":
    main(parse_args())
