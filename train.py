"""Re-train the ConvNeXt-Tiny poster classifier from the command line.

Example (dataset files are not included in Git):
    python train.py --csv data/MovieGenre.csv --archive data/images.zip

Uses a separate output directory so the validated v1.0 model is never overwritten.
The training method mirrors the team's practice-3 notebook: frozen ConvNeXt
backbone, BCEWithLogitsLoss with class weights, 80/20 split, and threshold search.
"""

import argparse
import csv
import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

ROOT = Path(__file__).resolve().parent
ORIGINAL_META = ROOT / "artifacts" / "meta.json"


class PosterDataset(Dataset):
    def __init__(self, records, genres, config):
        self.records = records
        self.genres = genres
        self.config = config
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=config["normalize_mean"],
                std=config["normalize_std"],
            ),
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record["path"]) as original:
            image = ImageOps.pad(
                original.convert("RGB"),
                (self.config["size"], self.config["size"]),
                method=Image.Resampling.BICUBIC,
                color=tuple(self.config["padding_color"]),
            )
        image = self.transform(image)
        target = torch.tensor(
            [float(genre in record["genres"]) for genre in self.genres],
            dtype=torch.float32,
        )
        return image, target


def collect_images(images_dir):
    """Accept filenames like 69027_Drama.jpg or train/69027.jpg."""
    mapping = {}
    for path in sorted(images_dir.rglob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        match = re.match(r"^(\d+)", path.stem)
        if match:
            mapping.setdefault(int(match.group(1)), path)
    return mapping


def read_records(csv_path, image_paths, genres):
    records = []
    seen = set()
    allowed = set(genres)
    with csv_path.open("r", encoding="ISO-8859-1", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"imdbId", "Genre"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV должен содержать столбцы imdbId и Genre")
        for row in reader:
            try:
                movie_id = int(float(row["imdbId"]))
            except (TypeError, ValueError, OverflowError):
                continue
            if movie_id in seen:
                continue
            seen.add(movie_id)
            if movie_id not in image_paths:
                continue
            targets = sorted({g.strip() for g in (row["Genre"] or "").split("|")} & allowed)
            if targets:
                records.append({"imdbId": movie_id, "path": image_paths[movie_id], "genres": targets})
    return records


def split_records(records, seed=42, test_size=0.2):
    """GroupShuffleSplit-style split by unique IMDb IDs, without sklearn."""
    groups = np.array(sorted({r["imdbId"] for r in records}))
    permuted = np.random.RandomState(seed).permutation(len(groups))
    test_count = int(math.ceil(len(groups) * test_size))
    validation_ids = set(groups[permuted[:test_count]].tolist())
    train_records = [r for r in records if r["imdbId"] not in validation_ids]
    validation_records = [r for r in records if r["imdbId"] in validation_ids]
    return train_records, validation_records


def metrics(truth, predicted):
    truth = truth.astype(bool)
    predicted = predicted.astype(bool)
    tp = np.logical_and(truth, predicted).sum(axis=0).astype(float)
    fp = np.logical_and(~truth, predicted).sum(axis=0).astype(float)
    fn = np.logical_and(truth, ~predicted).sum(axis=0).astype(float)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=(2 * tp + fp + fn) > 0)
    micro_denom = 2 * tp.sum() + fp.sum() + fn.sum()
    return {
        "Macro-F1": float(f1.mean()),
        "Micro-F1": float(2 * tp.sum() / micro_denom) if micro_denom else 0.0,
        "Macro-precision": float(precision.mean()),
        "Macro-recall": float(recall.mean()),
        "Exact match": float(np.all(truth == predicted, axis=1).mean()),
    }


def evaluate_model(model, loader, device, criterion):
    model.eval()
    all_probs, all_targets = [], []
    loss_sum = 0.0
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device)
            targets_device = targets.to(device)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, targets_device)
            loss_sum += float(loss.item()) * len(images)
            all_probs.append(torch.sigmoid(logits.float()).cpu().numpy())
            all_targets.append(targets.numpy())
    return (loss_sum / len(loader.dataset),
            np.concatenate(all_probs), np.concatenate(all_targets))


def main():
    parser = argparse.ArgumentParser(description="Обучение ConvNeXt-Tiny на постерах")
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "MovieGenre.csv")
    parser.add_argument("--images", type=Path, default=ROOT / "data" / "images")
    parser.add_argument("--archive", type=Path, help="ZIP с изображениями (альтернатива --images)")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "retrained")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=0, help="0: 32 для GPU, 8 для CPU")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.csv.is_file():
        parser.error(f"CSV не найден: {args.csv}")
    if args.epochs < 1:
        parser.error("--epochs должен быть >= 1")

    images_dir = args.images
    if args.archive:
        if not args.archive.is_file():
            parser.error(f"ZIP не найден: {args.archive}")
        images_dir = ROOT / "data" / "extracted"
        images_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.archive) as zf:
            zf.extractall(images_dir)
    if not images_dir.is_dir():
        parser.error(f"Папка изображений не найдена: {images_dir}")

    original_meta = json.loads(ORIGINAL_META.read_text(encoding="utf-8"))
    genres = original_meta["target_genres"]
    config = original_meta["preprocessing"]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = args.batch_size or (32 if device.type == "cuda" else 8)

    image_paths = collect_images(images_dir)
    records = read_records(args.csv, image_paths, genres)
    if len(records) < 100:
        parser.error(f"Найдено только {len(records)} размеченных постеров; проверьте CSV и изображения")
    train_records, val_records = split_records(records, seed=args.seed)
    print(f"Устройство: {device}. Train: {len(train_records)}, Validation: {len(val_records)}")

    train_dataset = PosterDataset(train_records, genres, config)
    val_dataset = PosterDataset(val_records, genres, config)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    train_counts = torch.tensor(
        [sum(g in record["genres"] for record in train_records) for g in genres],
        dtype=torch.float32,
    )
    negative_counts = len(train_records) - train_counts
    pos_weight = torch.sqrt(negative_counts / train_counts.clamp(min=1)).clamp(max=5).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(genres))
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.classifier[-1].parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.eval()  # Frozen backbone stays in inference mode.
        model.classifier[-1].train()
        train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.item()) * len(images)

        val_loss, val_probs, val_truth = evaluate_model(model, val_loader, device, criterion)
        f1 = metrics(val_truth, (val_probs >= 0.5).astype(np.int32))["Macro-F1"]
        scheduler.step(val_loss)
        print(f"Эпоха {epoch}/{args.epochs}: train_loss={train_loss / len(train_dataset):.4f}, "
              f"val_loss={val_loss:.4f}, Macro-F1@0.5={f1:.4f}")
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    _, probabilities, truth = evaluate_model(model, val_loader, device, criterion)
    choices = [(float(t), metrics(truth, (probabilities >= t).astype(np.int32)))
               for t in np.round(np.arange(0.30, 0.701, 0.05), 2)]
    threshold, best_metrics = max(choices, key=lambda pair: pair[1]["Macro-F1"])
    print(f"Лучшая эпоха: {best_epoch}, порог: {threshold:.2f}, "
          f"validation Macro-F1: {best_metrics['Macro-F1']:.4f}")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "architecture": "convnext_tiny",
        "state_dict": best_state,
        "num_classes": len(genres),
        "target_genres": genres,
        "threshold": threshold,
        "preprocessing": config,
        "model_mode": "frozen_backbone_trained_head",
        "best_epoch": best_epoch,
        "validation_metrics": best_metrics,
    }
    torch.save(checkpoint, output / "best_model.pt")

    metadata = {
        "project": original_meta["project"],
        "model_version": "1.1",
        "architecture": "convnext_tiny",
        "source_dataset": original_meta["source_dataset"],
        "train_count": len(train_records),
        "validation_count": len(val_records),
        "num_classes": len(genres),
        "target_genres": genres,
        "threshold": threshold,
        "preprocessing": config,
        "validation_metrics": best_metrics,
        "notes": "Новая версия: порог выбран на validation; независимый test не использовался.",
    }
    (output / "meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    rng = np.random.default_rng(args.seed)
    selected = rng.choice(len(val_records), size=min(5, len(val_records)), replace=False)
    etalon_images_dir = output / "etalon_images"
    etalon_images_dir.mkdir(exist_ok=True)
    examples = []
    for idx in selected:
        record = val_records[int(idx)]
        filename = f"{record['imdbId']}.jpg"
        with Image.open(record["path"]) as image:
            image.convert("RGB").save(etalon_images_dir / filename, "JPEG", quality=95)
        row_probs = probabilities[int(idx)]
        examples.append({
            "imdbId": record["imdbId"],
            "image_file": f"etalon_images/{filename}",
            "true_genres": record["genres"],
            "predicted_genres": [g for g, p in zip(genres, row_probs) if float(p) >= threshold],
            "probabilities": {g: round(float(p), 6) for g, p in zip(genres, row_probs)},
        })
    (output / "etalon.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Сохранены модель, meta.json, etalon.json и {len(examples)} постеров: {output}")
    print("Исходные артефакты artifacts/best_model.pt и artifacts/meta.json не менялись.")


if __name__ == "__main__":
    main()
