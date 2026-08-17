import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNet(nn.Module):
    def __init__(self, channel, num_classes, im_size):
        super().__init__()
        self.features, shape = self.make_layers(channel, im_size)
        self.classifier = nn.Linear(shape[0] * shape[1] * shape[2], num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def make_layers(self, channel, im_size):
        width = 128
        depth = 3
        size = [channel, 32 if im_size[0] == 28 else im_size[0], 32 if im_size[1] == 28 else im_size[1]]
        layers = []
        in_channels = channel
        for i in range(depth):
            layers.append(nn.Conv2d(in_channels, width, kernel_size=2, padding=2 if channel == 1 and i == 0 else 1))
            size[0] = width
            layers.append(nn.GroupNorm(width, width, affine=True))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.AvgPool2d(kernel_size=2, stride=2))
            size[1] //= 2
            size[2] //= 2
            in_channels = width
        return nn.Sequential(*layers), size


def get_network(channel, num_classes, im_size):
    return ConvNet(channel, num_classes, im_size)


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


def set_seed_diffaug(param):
    if param.latestseed == -1:
        return
    torch.random.manual_seed(param.latestseed)
    param.latestseed += 1


def rand_scale(x, param):
    ratio = param.ratio_scale
    set_seed_diffaug(param)
    sx = torch.rand(x.shape[0]) * (ratio - 1.0 / ratio) + 1.0 / ratio
    set_seed_diffaug(param)
    sy = torch.rand(x.shape[0]) * (ratio - 1.0 / ratio) + 1.0 / ratio
    theta = torch.tensor([[[sx[i], 0, 0], [0, sy[i], 0]] for i in range(x.shape[0])], dtype=torch.float)
    if param.batchmode:
        theta[:] = theta[0]
    grid = F.affine_grid(theta, x.shape, align_corners=True).to(x.device)
    return F.grid_sample(x, grid, align_corners=True)


def rand_rotate(x, param):
    set_seed_diffaug(param)
    angle = (torch.rand(x.shape[0]) - 0.5) * 2 * param.ratio_rotate / 180 * float(np.pi)
    theta = torch.tensor(
        [[[torch.cos(angle[i]), torch.sin(-angle[i]), 0], [torch.sin(angle[i]), torch.cos(angle[i]), 0]] for i in range(x.shape[0])],
        dtype=torch.float,
    )
    if param.batchmode:
        theta[:] = theta[0]
    grid = F.affine_grid(theta, x.shape, align_corners=True).to(x.device)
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
    if param.batchmode:
        tx[:] = tx[0]
        ty[:] = ty[0]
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
    if param.batchmode:
        ox[:] = ox[0]
        oy[:] = oy[0]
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


def diff_augment(x, strategy, param):
    if not strategy or strategy.lower() == "none":
        return x
    param.batchmode = False
    param.latestseed = -1
    policies = strategy.split("_")
    if param.aug_mode == "M":
        for policy in policies:
            for fn in AUGMENT_FNS[policy]:
                x = fn(x, param)
    else:
        policy = policies[torch.randint(0, len(policies), (1,)).item()]
        for fn in AUGMENT_FNS[policy]:
            x = fn(x, param)
    return x.contiguous()


class GSAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, model, alpha=0.4, rho=2.0, adaptive=True, eps=1e-12):
        super().__init__(params, dict(adaptive=adaptive))
        self.model = model
        self.base_optimizer = base_optimizer
        self.param_groups = self.base_optimizer.param_groups
        self.alpha = alpha
        self.rho = rho
        self.adaptive = adaptive
        self.eps = eps

    @torch.no_grad()
    def grad_norm(self, key=None, adaptive=False):
        norms = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = self.state[p][key] if key is not None else p.grad
                if adaptive:
                    g = torch.abs(p) * g
                norms.append(g.norm(p=2))
        return torch.norm(torch.stack(norms), p=2)

    @torch.no_grad()
    def perturb(self):
        norm = self.grad_norm(adaptive=self.adaptive)
        for group in self.param_groups:
            scale = self.rho / (norm + self.eps)
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_g"] = p.grad.detach().clone()
                e = p.grad * scale.to(p)
                if self.adaptive:
                    e = e * p.pow(2)
                p.add_(e)
                self.state[p]["e"] = e

    @torch.no_grad()
    def restore(self):
        for group in self.param_groups:
            for p in group["params"]:
                if "e" in self.state[p]:
                    p.sub_(self.state[p]["e"])

    @torch.no_grad()
    def decompose(self):
        inner = torch.zeros((), device=self.param_groups[0]["params"][0].device)
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    inner = inner + torch.sum(self.state[p]["old_g"] * p.grad)
        new_norm = self.grad_norm()
        old_norm = self.grad_norm(key="old_g")
        cosine = inner / (new_norm * old_norm + self.eps)
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                vertical = self.state[p]["old_g"] - cosine * old_norm * p.grad / (new_norm + self.eps)
                p.grad.add_(vertical, alpha=-self.alpha)

    def step_batch(self, criterion, images, labels):
        self.base_optimizer.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(images)
            loss = criterion(logits, labels)
        loss_value = loss.detach()
        loss.backward()
        self.perturb()
        self.base_optimizer.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits_perturbed = self.model(images)
            loss_perturbed = criterion(logits_perturbed, labels)
        loss_perturbed.backward()
        self.decompose()
        self.restore()
        self.base_optimizer.step()
        return logits, loss_value


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
