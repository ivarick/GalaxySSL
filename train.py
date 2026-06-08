import argparse
from contextlib import nullcontext
import csv
import json
import math
import random
import time
import warnings
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models import resnet18, resnet34
from PIL import Image


DATA_PATH = Path("data/Galaxy10_DECals.h5")
OUT_DIR = Path("outputs")
NUM_CLASSES = 10
CLASS_NAMES = [
    "disturbed",
    "merging",
    "round_smooth",
    "in_between_smooth",
    "cigar_smooth",
    "barred_spiral",
    "unbarred_tight_spiral",
    "unbarred_loose_spiral",
    "edge_on_without_bulge",
    "edge_on_with_bulge",
]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DEFAULT_ENCODER_CHECKPOINT = OUT_DIR / "checkpoints" / "simclr_encoder.pt"
DEFAULT_MODEL_CHECKPOINT = OUT_DIR / "checkpoints" / "finetune_frac_1.pt"

warnings.filterwarnings("ignore", message=".*Torch was not compiled with flash attention.*")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device_from_arg(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but PyTorch cannot see a CUDA GPU. "
            "Install a CUDA-enabled PyTorch build or pass --device cpu explicitly."
        )
    return torch.device(name)


def configure_device_args(args) -> torch.device:
    device = device_from_arg(args.device)
    args.pin_memory = bool(args.pin_memory and device.type == "cuda")
    return device


def amp_is_enabled(args, device: torch.device) -> bool:
    return bool(args.amp and device.type == "cuda")


def make_scheduler(args, optimizer):
    if args.scheduler == "none":
        return None
    if args.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(args.epochs, 1),
            eta_min=args.min_lr,
        )
    raise ValueError(f"Unknown scheduler: {args.scheduler}")


def autocast_context(use_amp: bool):
    if use_amp:
        return torch.amp.autocast("cuda")
    return nullcontext()


def make_grad_scaler(use_amp: bool):
    if use_amp:
        return torch.amp.GradScaler("cuda")
    return None


def current_lr(optimizer) -> float:
    return optimizer.param_groups[0]["lr"]


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def save_checkpoint(path: Path, model, optimizer, epoch: int, args, metrics=None, scheduler=None, extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "args": vars(args),
            "metrics": metrics or {},
            "extra": extra or {},
        },
        path,
    )


def load_checkpoint(path: Path, model, optimizer=None, scheduler=None, device=None):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    return checkpoint


class Galaxy10Dataset(Dataset):
    def __init__(
        self,
        h5_path: Path,
        indices=None,
        transform=None,
        two_views: bool = False,
        preload: bool = False,
    ):
        self.h5_path = Path(h5_path)
        self.indices = None if indices is None else np.asarray(indices, dtype=np.int64)
        self.transform = transform
        self.two_views = two_views
        self._h5 = None
        self.images = None
        with h5py.File(self.h5_path, "r") as f:
            if self.indices is None:
                self.length = len(f["ans"])
                self.labels = f["ans"][:].astype(np.int64)
            else:
                self.length = len(self.indices)
                self.labels = f["ans"][self.indices].astype(np.int64)
            if preload:
                self.images = f["images"][self.indices] if self.indices is not None else f["images"][:]

    def __len__(self):
        return self.length

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5"] = None
        return state

    def _file(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5

    def __getitem__(self, idx):
        real_idx = idx if self.indices is None else int(self.indices[idx])
        if self.images is None:
            f = self._file()
            image = f["images"][real_idx]
            label = int(f["ans"][real_idx])
        else:
            image = self.images[idx]
            label = int(self.labels[idx])
        if self.transform is None:
            image = torch.from_numpy(image).permute(2, 0, 1).float().div(255.0)
            return image, label
        if self.two_views:
            return self.transform(image), self.transform(image), label, real_idx
        return self.transform(image), label, real_idx


def supervised_transform(image_size: int, aug: str = "strong", erase_p: float = 0.1):
    if aug == "none":
        return eval_transform(image_size)
    if aug == "light":
        return T.Compose(
            [
                T.ToPILImage(),
                T.Resize((image_size, image_size)),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomRotation(180),
                T.ToTensor(),
                T.Normalize(MEAN, STD),
            ]
        )
    if aug == "strong":
        return T.Compose(
            [
                T.ToPILImage(),
                T.RandomResizedCrop(image_size, scale=(0.72, 1.0), ratio=(0.9, 1.1)),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomRotation(180),
                T.RandomApply(
                    [T.ColorJitter(brightness=0.18, contrast=0.22, saturation=0.15, hue=0.01)],
                    p=0.35,
                ),
                T.ToTensor(),
                T.Normalize(MEAN, STD),
                T.RandomErasing(p=erase_p, scale=(0.01, 0.045), ratio=(0.5, 2.0), value="random"),
            ]
        )
    raise ValueError(f"Unknown augmentation mode: {aug}")


def eval_transform(image_size: int):
    return T.Compose(
        [
            T.ToPILImage(),
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ]
    )


def file_eval_transform(image_size: int):
    return T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ]
    )


def simclr_transform(image_size: int):
    return T.Compose(
        [
            T.ToPILImage(),
            T.RandomResizedCrop(image_size, scale=(0.55, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(180),
            T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.02),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ]
    )


def make_splits(h5_path: Path, seed: int, val_size: float = 0.15, test_size: float = 0.15):
    split_dir = OUT_DIR / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    split_path = split_dir / f"seed_{seed}.npz"
    if split_path.exists():
        data = np.load(split_path)
        return data["train_idx"], data["val_idx"], data["test_idx"]

    with h5py.File(h5_path, "r") as f:
        labels = f["ans"][:].astype(np.int64)

    indices = np.arange(len(labels))
    train_val, test_idx = train_test_split(
        indices, test_size=test_size, random_state=seed, stratify=labels
    )
    relative_val = val_size / (1.0 - test_size)
    train_idx, val_idx = train_test_split(
        train_val,
        test_size=relative_val,
        random_state=seed,
        stratify=labels[train_val],
    )
    np.savez(split_path, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)
    return train_idx, val_idx, test_idx


def label_fraction(indices, labels, fraction: float, seed: int):
    if fraction >= 1.0:
        return indices
    requested = max(1, int(round(len(indices) * fraction)))
    present_classes = len(np.unique(labels[indices]))
    if requested < present_classes:
        rng = np.random.default_rng(seed)
        return np.sort(rng.choice(indices, size=requested, replace=False))
    chosen, _ = train_test_split(
        indices,
        train_size=fraction,
        random_state=seed,
        stratify=labels[indices],
    )
    return np.sort(chosen)


def cap_indices(indices, labels, max_samples: int, seed: int):
    if max_samples <= 0 or max_samples >= len(indices):
        return indices
    present_classes = len(np.unique(labels[indices]))
    if max_samples < present_classes:
        rng = np.random.default_rng(seed)
        return np.sort(rng.choice(indices, size=max_samples, replace=False))
    chosen, _ = train_test_split(
        indices,
        train_size=max_samples,
        random_state=seed,
        stratify=labels[indices],
    )
    return np.sort(chosen)


class CompactViTEncoder(nn.Module):
    def __init__(
        self,
        image_size: int = 128,
        patch_size: int = 16,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("--image-size must be divisible by --patch-size for compact_vit.")
        if embed_dim % num_heads != 0:
            raise ValueError("--vit-dim must be divisible by --vit-heads.")

        grid_size = image_size // patch_size
        num_patches = grid_size * grid_size
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.patch_embed.weight, std=0.02)
        if self.patch_embed.bias is not None:
            nn.init.zeros_(self.patch_embed.bias)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.pos_drop(x + self.pos_embed)
        x = self.blocks(x)
        return self.norm(x[:, 0])


def make_encoder(args):
    if args.model == "resnet18":
        model = resnet18(weights=None)
        dim = model.fc.in_features
        model.fc = nn.Identity()
        return model, dim
    if args.model == "resnet34":
        model = resnet34(weights=None)
        dim = model.fc.in_features
        model.fc = nn.Identity()
        return model, dim
    if args.model == "compact_vit":
        model = CompactViTEncoder(
            image_size=args.image_size,
            patch_size=args.patch_size,
            embed_dim=args.vit_dim,
            depth=args.vit_depth,
            num_heads=args.vit_heads,
            mlp_ratio=args.vit_mlp_ratio,
            dropout=args.vit_dropout,
        )
        return model, args.vit_dim
    raise ValueError(f"Unknown model: {args.model}")


class Classifier(nn.Module):
    def __init__(self, args, num_classes=NUM_CLASSES):
        super().__init__()
        self.encoder, dim = make_encoder(args)
        self.dropout = nn.Dropout(p=args.dropout)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x):
        return self.head(self.dropout(self.encoder(x)))


class SimCLR(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.encoder, dim = make_encoder(args)
        self.projector = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, args.projection_dim),
        )

    def forward(self, x):
        features = self.encoder(x)
        projections = self.projector(features)
        return F.normalize(projections, dim=1)


class ImagePathDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths = list(paths)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        image = Image.open(path).convert("RGB")
        return self.transform(image), str(path)


def nt_xent_loss(z1, z2, temperature: float):
    batch_size = z1.size(0)
    z = torch.cat([z1, z2], dim=0).float()
    similarity = torch.mm(z, z.t()) / temperature
    mask = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
    similarity = similarity.masked_fill(mask, torch.finfo(similarity.dtype).min)
    positives = torch.cat(
        [torch.arange(batch_size, 2 * batch_size), torch.arange(0, batch_size)]
    ).to(z.device)
    return F.cross_entropy(similarity, positives)


def mixup_batch(images, labels, alpha: float):
    if alpha <= 0 or images.size(0) < 2:
        return images, labels, None, 1.0
    lam = float(np.random.beta(alpha, alpha))
    order = torch.randperm(images.size(0), device=images.device)
    mixed_images = lam * images + (1.0 - lam) * images[order]
    return mixed_images, labels, labels[order], lam


def classification_loss(logits, labels, label_smoothing: float, labels_b=None, lam: float = 1.0):
    if labels_b is None:
        return F.cross_entropy(logits, labels, label_smoothing=label_smoothing)
    loss_a = F.cross_entropy(logits, labels, label_smoothing=label_smoothing)
    loss_b = F.cross_entropy(logits, labels_b, label_smoothing=label_smoothing)
    return lam * loss_a + (1.0 - lam) * loss_b


def tta_variants(images):
    variants = []
    for k in range(4):
        rotated = torch.rot90(images, k=k, dims=(2, 3))
        variants.append(rotated)
        variants.append(torch.flip(rotated, dims=(3,)))
    return variants


def predict_logits(model, images, use_amp: bool = False, use_tta: bool = False):
    with autocast_context(use_amp):
        if not use_tta:
            return model(images)
        logits = [model(variant) for variant in tta_variants(images)]
        return torch.stack(logits, dim=0).mean(dim=0)


def loaders(args, mode: str, label_frac: float = 1.0):
    train_idx, val_idx, test_idx = make_splits(args.data, args.seed)
    with h5py.File(args.data, "r") as f:
        labels = f["ans"][:].astype(np.int64)
    train_idx = label_fraction(train_idx, labels, label_frac, args.seed)
    train_idx = cap_indices(train_idx, labels, args.max_train_samples, args.seed)
    val_idx = cap_indices(val_idx, labels, args.max_eval_samples, args.seed)
    test_idx = cap_indices(test_idx, labels, args.max_eval_samples, args.seed)
    train_idx = np.sort(train_idx)
    val_idx = np.sort(val_idx)
    test_idx = np.sort(test_idx)

    if mode == "simclr":
        train_ds = Galaxy10Dataset(
            args.data,
            train_idx,
            simclr_transform(args.image_size),
            two_views=True,
            preload=args.preload or args.preload_debug_splits,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=args.pin_memory,
            drop_last=True,
        )
        return train_loader, None, None

    train_ds = Galaxy10Dataset(
        args.data,
        train_idx,
        supervised_transform(args.image_size, args.aug, args.erase_p),
        preload=args.preload or args.preload_debug_splits,
    )
    val_ds = Galaxy10Dataset(
        args.data,
        val_idx,
        eval_transform(args.image_size),
        preload=args.preload or args.preload_debug_splits,
    )
    test_ds = Galaxy10Dataset(
        args.data,
        test_idx,
        eval_transform(args.image_size),
        preload=args.preload or args.preload_debug_splits,
    )
    sampler = None
    if args.balanced:
        counts = np.bincount(train_ds.labels, minlength=NUM_CLASSES)
        class_weights = 1.0 / np.maximum(counts, 1)
        sample_weights = class_weights[train_ds.labels]
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=args.pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=args.pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=args.pin_memory,
    )
    return train_loader, val_loader, test_loader


def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    scaler=None,
    use_amp: bool = False,
    label_smoothing: float = 0.0,
    mixup_alpha: float = 0.0,
):
    model.train()
    total_loss = 0.0
    y_true, y_pred = [], []
    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        images, labels_a, labels_b, lam = mixup_batch(images, labels, mixup_alpha)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(use_amp):
            logits = model(images)
            loss = classification_loss(logits, labels_a, label_smoothing, labels_b, lam)
        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total_loss += loss.item() * images.size(0)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(logits.argmax(1).cpu().tolist())
    return total_loss / len(loader.dataset), accuracy_score(y_true, y_pred)


@torch.no_grad()
def evaluate(model, loader, device, use_amp: bool = False, use_tta: bool = False):
    model.eval()
    total_loss = 0.0
    y_true, y_pred = [], []
    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = predict_logits(model, images, use_amp, use_tta)
        loss = F.cross_entropy(logits, labels)
        total_loss += loss.item() * images.size(0)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(logits.argmax(1).cpu().tolist())
    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(y_true, y_pred),
        "report": classification_report(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        ),
    }


def serializable_args(args):
    payload = {}
    for key, value in vars(args).items():
        payload[key] = str(value) if isinstance(value, Path) else value
    return payload


def model_suffix(args):
    return "" if args.model == "resnet18" else f"_{args.model}"


def supervised_run_name(args):
    return f"supervised{model_suffix(args)}_frac_{args.label_frac:g}"


def finetune_run_name(args):
    return f"finetune{model_suffix(args)}_frac_{args.label_frac:g}"


def simclr_checkpoint_paths(args):
    if args.model == "resnet18":
        return (
            OUT_DIR / "checkpoints" / "simclr.pt",
            OUT_DIR / "checkpoints" / "simclr_encoder.pt",
        )
    return (
        OUT_DIR / "checkpoints" / f"simclr_{args.model}.pt",
        OUT_DIR / "checkpoints" / f"simclr_{args.model}_encoder.pt",
    )


def resolve_default_checkpoint_paths(args):
    if args.model != "resnet18" and args.encoder_checkpoint == DEFAULT_ENCODER_CHECKPOINT:
        _, args.encoder_checkpoint = simclr_checkpoint_paths(args)
    if args.model != "resnet18" and args.model_checkpoint == DEFAULT_MODEL_CHECKPOINT:
        args.model_checkpoint = OUT_DIR / "checkpoints" / f"finetune_{args.model}_frac_1.pt"


def apply_model_config_from_checkpoint(args, checkpoint):
    checkpoint_args = checkpoint.get("args", {})
    for key in [
        "model",
        "image_size",
        "patch_size",
        "vit_dim",
        "vit_depth",
        "vit_heads",
        "vit_mlp_ratio",
        "vit_dropout",
        "dropout",
    ]:
        if key in checkpoint_args:
            setattr(args, key, checkpoint_args[key])


def save_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def dataset_info(h5_path: Path):
    with h5py.File(h5_path, "r") as f:
        labels = f["ans"][:].astype(np.int64)
        images = f["images"]
        counts = np.bincount(labels, minlength=NUM_CLASSES)
        return {
            "path": str(h5_path),
            "num_images": int(len(labels)),
            "image_shape": list(images.shape[1:]),
            "image_dtype": str(images.dtype),
            "num_classes": NUM_CLASSES,
            "class_names": CLASS_NAMES,
            "class_counts": {CLASS_NAMES[i]: int(counts[i]) for i in range(NUM_CLASSES)},
        }


def run_supervised(args):
    seed_everything(args.seed)
    device = configure_device_args(args)
    train_loader, val_loader, test_loader = loaders(args, "supervised", args.label_frac)
    model = Classifier(args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = make_scheduler(args, optimizer)
    use_amp = amp_is_enabled(args, device)
    scaler = make_grad_scaler(use_amp)

    run_name = supervised_run_name(args)
    best_acc = -math.inf
    history = []
    start_epoch = 1
    best_path = OUT_DIR / "checkpoints" / f"{run_name}.pt"
    last_path = OUT_DIR / "checkpoints" / f"{run_name}_last.pt"
    csv_path = OUT_DIR / "metrics" / f"{run_name}.csv"

    if args.resume:
        checkpoint = load_checkpoint(args.resume, model, optimizer, scheduler, device)
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        extra = checkpoint.get("extra", {})
        best_acc = float(extra.get("best_acc", checkpoint.get("metrics", {}).get("accuracy", -math.inf)))
        history = list(extra.get("history", []))
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    patience_left = args.patience
    for epoch in range(1, args.epochs + 1):
        if epoch < start_epoch:
            continue
        started = time.time()
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            scaler,
            use_amp,
            args.label_smoothing,
            args.mixup_alpha,
        )
        should_eval = epoch % args.eval_every == 0 or epoch == args.epochs
        val_metrics = evaluate(model, val_loader, device, use_amp) if should_eval else None
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_metrics["loss"] if val_metrics else None,
            "val_accuracy": val_metrics["accuracy"] if val_metrics else None,
            "lr": current_lr(optimizer),
            "seconds": round(time.time() - started, 2),
        }
        history.append(row)
        print(json.dumps(row))
        append_csv(csv_path, row)
        if scheduler is not None:
            scheduler.step()
        save_checkpoint(last_path, model, optimizer, epoch, args, val_metrics, scheduler, {"best_acc": best_acc, "history": history})
        if val_metrics and val_metrics["accuracy"] > best_acc:
            best_acc = val_metrics["accuracy"]
            save_checkpoint(best_path, model, optimizer, epoch, args, val_metrics, scheduler, {"best_acc": best_acc, "history": history})
            patience_left = args.patience
        elif val_metrics and args.patience > 0:
            patience_left -= 1
            if patience_left <= 0:
                print(f"early stopping at epoch {epoch}")
                break

    checkpoint = torch.load(best_path if best_path.exists() else last_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    test_metrics = evaluate(model, test_loader, device, use_amp, args.tta)
    save_json(
        OUT_DIR / "metrics" / f"{run_name}.json",
        {
            "run_name": run_name,
            "command": "supervised",
            "args": serializable_args(args),
            "class_names": CLASS_NAMES,
            "history": history,
            "test": test_metrics,
        },
    )
    print(f"saved {best_path}")
    print(json.dumps({"test_accuracy": test_metrics["accuracy"]}))


def run_simclr(args):
    seed_everything(args.seed)
    device = configure_device_args(args)
    train_loader, _, _ = loaders(args, "simclr", 1.0)
    model = SimCLR(args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = make_scheduler(args, optimizer)
    use_amp = amp_is_enabled(args, device)
    scaler = make_grad_scaler(use_amp)
    history = []
    start_epoch = 1
    full_path, encoder_path = simclr_checkpoint_paths(args)
    csv_path = OUT_DIR / "metrics" / f"simclr{model_suffix(args)}_pretrain.csv"

    if args.resume:
        checkpoint = load_checkpoint(args.resume, model, optimizer, scheduler, device)
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        history = list(checkpoint.get("extra", {}).get("history", []))
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    for epoch in range(1, args.epochs + 1):
        if epoch < start_epoch:
            continue
        started = time.time()
        model.train()
        total_loss = 0.0
        seen = 0
        for x1, x2, _, _ in train_loader:
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(use_amp):
                z1 = model(x1)
                z2 = model(x2)
                loss = nt_xent_loss(z1, z2, args.temperature)
            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * x1.size(0)
            seen += x1.size(0)
        row = {
            "epoch": epoch,
            "simclr_loss": total_loss / seen,
            "lr": current_lr(optimizer),
            "seconds": round(time.time() - started, 2),
        }
        history.append(row)
        print(json.dumps(row))
        append_csv(csv_path, row)
        if scheduler is not None:
            scheduler.step()
        save_checkpoint(full_path, model, optimizer, epoch, args, row, scheduler, {"history": history})
        save_checkpoint(encoder_path, model.encoder, None, epoch, args, row, None, {"history": history})
    save_json(
        OUT_DIR / "metrics" / f"simclr{model_suffix(args)}_pretrain.json",
        {
            "run_name": f"simclr{model_suffix(args)}_pretrain",
            "command": "simclr",
            "args": serializable_args(args),
            "history": history,
        },
    )
    print(f"saved {encoder_path}")


def run_finetune(args):
    seed_everything(args.seed)
    device = configure_device_args(args)
    train_loader, val_loader, test_loader = loaders(args, "finetune", args.label_frac)
    model = Classifier(args).to(device)
    if not args.resume:
        ckpt = torch.load(args.encoder_checkpoint, map_location=device, weights_only=False)
        state = ckpt["model"]
        missing, unexpected = model.encoder.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(json.dumps({"missing_keys": missing, "unexpected_keys": unexpected}))
    if args.freeze_encoder:
        for parameter in model.encoder.parameters():
            parameter.requires_grad = False
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = make_scheduler(args, optimizer)
    use_amp = amp_is_enabled(args, device)
    scaler = make_grad_scaler(use_amp)

    run_name = finetune_run_name(args)
    best_acc = -math.inf
    history = []
    start_epoch = 1
    best_path = OUT_DIR / "checkpoints" / f"{run_name}.pt"
    last_path = OUT_DIR / "checkpoints" / f"{run_name}_last.pt"
    csv_path = OUT_DIR / "metrics" / f"{run_name}.csv"

    if args.resume:
        checkpoint = load_checkpoint(args.resume, model, optimizer, scheduler, device)
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        extra = checkpoint.get("extra", {})
        best_acc = float(extra.get("best_acc", checkpoint.get("metrics", {}).get("accuracy", -math.inf)))
        history = list(extra.get("history", []))
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    patience_left = args.patience
    for epoch in range(1, args.epochs + 1):
        if epoch < start_epoch:
            continue
        started = time.time()
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            scaler,
            use_amp,
            args.label_smoothing,
            args.mixup_alpha,
        )
        should_eval = epoch % args.eval_every == 0 or epoch == args.epochs
        val_metrics = evaluate(model, val_loader, device, use_amp) if should_eval else None
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_metrics["loss"] if val_metrics else None,
            "val_accuracy": val_metrics["accuracy"] if val_metrics else None,
            "lr": current_lr(optimizer),
            "seconds": round(time.time() - started, 2),
        }
        history.append(row)
        print(json.dumps(row))
        append_csv(csv_path, row)
        if scheduler is not None:
            scheduler.step()
        save_checkpoint(last_path, model, optimizer, epoch, args, val_metrics, scheduler, {"best_acc": best_acc, "history": history})
        if val_metrics and val_metrics["accuracy"] > best_acc:
            best_acc = val_metrics["accuracy"]
            save_checkpoint(best_path, model, optimizer, epoch, args, val_metrics, scheduler, {"best_acc": best_acc, "history": history})
            patience_left = args.patience
        elif val_metrics and args.patience > 0:
            patience_left -= 1
            if patience_left <= 0:
                print(f"early stopping at epoch {epoch}")
                break

    checkpoint = torch.load(best_path if best_path.exists() else last_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    test_metrics = evaluate(model, test_loader, device, use_amp, args.tta)
    save_json(
        OUT_DIR / "metrics" / f"{run_name}.json",
        {
            "run_name": run_name,
            "command": "finetune",
            "args": serializable_args(args),
            "class_names": CLASS_NAMES,
            "history": history,
            "test": test_metrics,
        },
    )
    print(f"saved {best_path}")
    print(json.dumps({"test_accuracy": test_metrics["accuracy"]}))


@torch.no_grad()
def collect_embeddings(args):
    seed_everything(args.seed)
    device = configure_device_args(args)
    ckpt = torch.load(args.model_checkpoint, map_location=device, weights_only=False)
    apply_model_config_from_checkpoint(args, ckpt)
    _, _, test_loader = loaders(args, "embed", 1.0)
    model = Classifier(args).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    embeddings, labels, indices = [], [], []
    for images, y, idx in test_loader:
        images = images.to(device, non_blocking=True)
        emb = model.encoder(images).cpu().numpy()
        embeddings.append(emb)
        labels.append(y.numpy())
        indices.append(idx.numpy())

    embeddings = np.concatenate(embeddings)
    labels = np.concatenate(labels)
    indices = np.concatenate(indices)

    out_path = OUT_DIR / "embeddings" / "test_embeddings.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, embeddings=embeddings, labels=labels, indices=indices)
    print(f"saved {out_path}")
    return out_path


def run_embed(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    try:
        import umap
    except Exception:
        umap = None

    path = collect_embeddings(args)
    data = np.load(path)
    embeddings = data["embeddings"]
    labels = data["labels"]

    max_points = min(args.max_points, len(labels))
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(len(labels), max_points, replace=False)
    x = embeddings[chosen]
    y = labels[chosen]
    reducer_name = "umap" if umap is not None else "tsne"
    if umap is not None:
        coords = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=args.seed).fit_transform(x)
    else:
        coords = TSNE(n_components=2, init="pca", learning_rate="auto", random_state=args.seed).fit_transform(x)

    plt.figure(figsize=(9, 7))
    scatter = plt.scatter(coords[:, 0], coords[:, 1], c=y, cmap="tab10", s=12, alpha=0.85)
    plt.legend(*scatter.legend_elements(), title="Class", loc="best", fontsize="small")
    plt.title(f"Galaxy10 test embeddings ({reducer_name.upper()})")
    plt.tight_layout()
    plot_path = OUT_DIR / "figures" / f"embeddings_{reducer_name}.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=180)
    print(f"saved {plot_path}")


def run_neighbors(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.neighbors import NearestNeighbors

    emb_path = collect_embeddings(args)
    data = np.load(emb_path)
    embeddings = data["embeddings"]
    labels = data["labels"]
    indices = data["indices"]

    nn_model = NearestNeighbors(n_neighbors=args.k + 1, metric="cosine")
    nn_model.fit(embeddings)
    query_rows = np.linspace(0, len(indices) - 1, num=min(args.queries, len(indices)), dtype=int)

    raw_ds = Galaxy10Dataset(args.data)
    fig, axes = plt.subplots(len(query_rows), args.k + 1, figsize=(2.2 * (args.k + 1), 2.2 * len(query_rows)))
    if len(query_rows) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, q in enumerate(query_rows):
        distances, neighbors = nn_model.kneighbors(embeddings[q : q + 1])
        for col, n in enumerate(neighbors[0]):
            img, _ = raw_ds[int(indices[n])]
            axes[row, col].imshow(img.permute(1, 2, 0).numpy())
            title = "query" if col == 0 else f"nn {col}"
            axes[row, col].set_title(f"{title}\ny={int(labels[n])}", fontsize=9)
            axes[row, col].axis("off")

    plt.tight_layout()
    out_path = OUT_DIR / "figures" / "nearest_neighbors.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    print(f"saved {out_path}")


def run_compare(args):
    rows = []
    metrics_dir = OUT_DIR / "metrics"
    for path in sorted(metrics_dir.glob("*.json")):
        if path.stem.startswith("simclr") and path.stem.endswith("pretrain"):
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        run_args = payload.get("args", {})
        test = payload.get("test", {})
        val_scores = [
            r.get("val_accuracy")
            for r in payload.get("history", [])
            if isinstance(r.get("val_accuracy"), (int, float))
        ]
        rows.append(
            {
                "run": path.stem,
                "command": payload.get("command"),
                "model": run_args.get("model", "resnet18"),
                "label_frac": run_args.get("label_frac"),
                "test_accuracy": test.get("accuracy"),
                "test_macro_f1": test.get("report", {}).get("macro avg", {}).get("f1-score"),
                "test_weighted_f1": test.get("report", {}).get("weighted avg", {}).get("f1-score"),
                "best_val_accuracy": max(val_scores, default=None),
            }
        )

    if not rows:
        print("No classification metrics found in outputs/metrics yet.")
        return

    out_path = OUT_DIR / "metrics" / "comparison.csv"
    lines = ["run,command,model,label_frac,best_val_accuracy,test_accuracy,test_macro_f1,test_weighted_f1"]
    for row in rows:
        lines.append(
            f"{row['run']},{row['command']},{row['model']},{row['label_frac']},"
            f"{row['best_val_accuracy']},{row['test_accuracy']},"
            f"{row['test_macro_f1']},{row['test_weighted_f1']}"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_path.read_text(encoding="utf-8"))


def run_dataset_info(args):
    info = dataset_info(args.data)
    train_idx, val_idx, test_idx = make_splits(args.data, args.seed)
    split_summary = {
        "seed": args.seed,
        "train": int(len(train_idx)),
        "val": int(len(val_idx)),
        "test": int(len(test_idx)),
    }
    payload = {"dataset": info, "split": split_summary}
    out_path = OUT_DIR / "metrics" / "dataset_info.json"
    save_json(out_path, payload)
    print(json.dumps(payload, indent=2))
    print(f"saved {out_path}")


def find_image_paths(input_path: Path):
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {input_path.suffix}")
        return [input_path]
    if input_path.is_dir():
        return sorted(
            path
            for path in input_path.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    raise FileNotFoundError(f"Input path not found: {input_path}")


@torch.no_grad()
def run_infer(args):
    if args.input is None:
        raise ValueError("infer requires --input path/to/image_or_folder")
    paths = find_image_paths(args.input)
    if not paths:
        raise ValueError(f"No supported image files found in {args.input}")

    device = configure_device_args(args)
    use_amp = amp_is_enabled(args, device)
    checkpoint = torch.load(args.model_checkpoint, map_location=device, weights_only=False)
    apply_model_config_from_checkpoint(args, checkpoint)
    model = Classifier(args).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    dataset = ImagePathDataset(paths, file_eval_transform(args.image_size))
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=args.pin_memory,
    )

    rows = []
    top_k = min(args.top_k, NUM_CLASSES)
    for images, batch_paths in loader:
        images = images.to(device, non_blocking=True)
        logits = predict_logits(model, images, use_amp, args.tta)
        probs = F.softmax(logits, dim=1)
        scores, labels = probs.topk(top_k, dim=1)
        for path, sample_scores, sample_labels in zip(batch_paths, scores.cpu(), labels.cpu()):
            best_label = int(sample_labels[0])
            row = {
                "path": path,
                "predicted_label": best_label,
                "predicted_class": CLASS_NAMES[best_label],
                "confidence": float(sample_scores[0]),
            }
            for rank, (label, score) in enumerate(zip(sample_labels.tolist(), sample_scores.tolist()), start=1):
                row[f"top{rank}_label"] = int(label)
                row[f"top{rank}_class"] = CLASS_NAMES[int(label)]
                row[f"top{rank}_confidence"] = float(score)
            rows.append(row)
            print(json.dumps(row))

    out_path = args.output or (OUT_DIR / "inference" / "predictions.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {out_path}")


def run_dry_run(args):
    seed_everything(args.seed)
    device = configure_device_args(args)
    if args.max_train_samples <= 0:
        args.max_train_samples = args.batch_size
    if args.max_eval_samples <= 0:
        args.max_eval_samples = args.batch_size
    train_loader, val_loader, _ = loaders(args, "supervised", args.label_frac)
    model = Classifier(args).to(device)
    images, labels, indices = next(iter(train_loader))
    images = images.to(device)
    labels = labels.to(device)
    with torch.no_grad():
        logits = predict_logits(model, images, amp_is_enabled(args, device), args.tta)
        loss = F.cross_entropy(logits, labels)
    val_images, _, _ = next(iter(val_loader))
    print(
        json.dumps(
            {
                "device": str(device),
                "cuda_available": torch.cuda.is_available(),
                "train_batch_shape": list(images.shape),
                "val_batch_shape": list(val_images.shape),
                "logits_shape": list(logits.shape),
                "loss": float(loss),
                "indices_preview": indices[:5].tolist(),
            }
        )
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Local Galaxy10 DECals supervised and SimCLR training.")
    parser.add_argument(
        "command",
        choices=[
            "dataset-info",
            "dry-run",
            "supervised",
            "simclr",
            "finetune",
            "embed",
            "neighbors",
            "compare",
            "infer",
        ],
    )
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", choices=["resnet18", "resnet34", "compact_vit"], default="resnet18")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--pin-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use pinned host memory when running on CUDA.",
    )
    parser.add_argument("--preload", action="store_true", help="Load selected train/eval splits into RAM before training.")
    parser.add_argument(
        "--preload-debug-splits",
        action="store_true",
        help="Load only the selected split indices into RAM. Useful with sample caps.",
    )
    parser.add_argument("--max-train-samples", type=int, default=0, help="Optional local debug cap.")
    parser.add_argument("--max-eval-samples", type=int, default=0, help="Optional local debug cap.")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--scheduler", choices=["none", "cosine"], default="cosine")
    parser.add_argument("--min-lr", type=float, default=1e-5, help="Cosine scheduler floor.")
    parser.add_argument("--eval-every", type=int, default=1, help="Validate every N epochs.")
    parser.add_argument("--patience", type=int, default=8, help="Early stop after N validation checks without improvement. 0 disables it.")
    parser.add_argument("--resume", type=Path, help="Resume from a *_last.pt or simclr.pt checkpoint.")
    parser.add_argument("--amp", action="store_true", help="Use CUDA mixed precision. Ignored on CPU.")
    parser.add_argument("--balanced", action="store_true", help="Use balanced class sampling for supervised/fine-tune training.")
    parser.add_argument("--freeze-encoder", action="store_true", help="For finetune: train only the classifier head.")
    parser.add_argument("--aug", choices=["none", "light", "strong"], default="strong", help="Supervised training augmentation strength.")
    parser.add_argument("--erase-p", type=float, default=0.1, help="Random erasing probability for strong augmentation.")
    parser.add_argument("--dropout", type=float, default=0.3, help="Classifier dropout probability.")
    parser.add_argument("--patch-size", type=int, default=16, help="Patch size for compact_vit.")
    parser.add_argument("--vit-dim", type=int, default=192, help="Embedding dimension for compact_vit.")
    parser.add_argument("--vit-depth", type=int, default=6, help="Transformer encoder depth for compact_vit.")
    parser.add_argument("--vit-heads", type=int, default=6, help="Attention heads for compact_vit.")
    parser.add_argument("--vit-mlp-ratio", type=float, default=4.0, help="MLP expansion ratio for compact_vit.")
    parser.add_argument("--vit-dropout", type=float, default=0.1, help="Transformer dropout for compact_vit.")
    parser.add_argument("--label-smoothing", type=float, default=0.05, help="Cross-entropy label smoothing.")
    parser.add_argument("--mixup-alpha", type=float, default=0.2, help="Mixup alpha for supervised/fine-tune training. 0 disables it.")
    parser.add_argument("--tta", action="store_true", help="Use rotation/flip test-time augmentation for final test and inference.")
    parser.add_argument("--label-frac", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--encoder-checkpoint", type=Path, default=OUT_DIR / "checkpoints" / "simclr_encoder.pt")
    parser.add_argument("--model-checkpoint", type=Path, default=OUT_DIR / "checkpoints" / "finetune_frac_1.pt")
    parser.add_argument("--max-points", type=int, default=2500)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--queries", type=int, default=6)
    parser.add_argument("--input", type=Path, help="For infer: image file or folder.")
    parser.add_argument("--output", type=Path, help="For infer: output CSV path.")
    parser.add_argument("--top-k", type=int, default=3, help="For infer: number of classes to report.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.command not in {"compare", "infer"} and not args.data.exists():
        raise FileNotFoundError(f"Dataset not found: {args.data}")
    if args.eval_every < 1:
        raise ValueError("--eval-every must be >= 1")
    if not 0.0 < args.label_frac <= 1.0:
        raise ValueError("--label-frac must be in the range (0, 1].")
    if not 0.0 <= args.dropout < 1.0:
        raise ValueError("--dropout must be in the range [0, 1).")
    if not 0.0 <= args.label_smoothing < 1.0:
        raise ValueError("--label-smoothing must be in the range [0, 1).")
    if args.mixup_alpha < 0.0:
        raise ValueError("--mixup-alpha must be >= 0.")
    if not 0.0 <= args.erase_p <= 1.0:
        raise ValueError("--erase-p must be in the range [0, 1].")
    if args.patch_size <= 0:
        raise ValueError("--patch-size must be positive.")
    if args.vit_depth <= 0:
        raise ValueError("--vit-depth must be positive.")
    if args.vit_heads <= 0:
        raise ValueError("--vit-heads must be positive.")
    if args.vit_dim <= 0:
        raise ValueError("--vit-dim must be positive.")
    if args.model == "compact_vit" and args.image_size % args.patch_size != 0:
        raise ValueError("--image-size must be divisible by --patch-size for compact_vit.")
    if args.model == "compact_vit" and args.vit_dim % args.vit_heads != 0:
        raise ValueError("--vit-dim must be divisible by --vit-heads for compact_vit.")
    resolve_default_checkpoint_paths(args)
    if args.command == "dataset-info":
        run_dataset_info(args)
    elif args.command == "dry-run":
        run_dry_run(args)
    elif args.command == "supervised":
        run_supervised(args)
    elif args.command == "simclr":
        run_simclr(args)
    elif args.command == "finetune":
        run_finetune(args)
    elif args.command == "embed":
        run_embed(args)
    elif args.command == "neighbors":
        run_neighbors(args)
    elif args.command == "compare":
        run_compare(args)
    elif args.command == "infer":
        run_infer(args)


if __name__ == "__main__":
    main()
