"""
ResNet (Zenab) - Petals to the Metal, 104 classes.

Built on Hana's frozen data contract (shared/ + data/raw/). Run from the project
root (the folder that contains `shared/` and `data/raw/`).

Stage 1 ("head")    : backbone frozen, only the new 104-class head is trained.
Stage 2 ("finetune"): layer4 + head are trained, earlier layers stay frozen.
Grid                : fine-tune learning rate x head dropout (>=2 LRs, >=1 extra hyperparameter).
Checkpoints         : one per epoch; best chosen on VALIDATION only.
Validation          : separate `val` command exports full validation probabilities for ensemble selection.
Test                : separate `test` command, run once after everything is frozen.

Usage
-----
    python resnet_experiments.py train                       # full grid
    python resnet_experiments.py train --max-batches 3 --head-epochs 1 --ft-epochs 1 \
           --lrs 1e-4,3e-4 --dropouts 0.0 --out results/resnet_smoke   # quick dry run
    python resnet_experiments.py val                         # export validation probabilities
    python resnet_experiments.py test                        # ONLY when the config is final
"""
import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NUM_CLASSES = 104
SEED = 42


# --------------------------------------------------------------------------- model
def build_model(arch="resnet50", dropout=0.0, pretrained=True):
    """ImageNet-pretrained ResNet with a new 104-class head (Dropout -> Linear)."""
    ctor = {"resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
            "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
            "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2)}[arch]
    model = ctor[0](weights=ctor[1] if pretrained else None)
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, NUM_CLASSES))
    return model


FROZEN_ALWAYS = ["conv1", "bn1", "layer1", "layer2", "layer3"]


def configure_stage(model, stage):
    """Set requires_grad for the stage. Returns the list of trainable module names."""
    for p in model.parameters():
        p.requires_grad = False
    trainable = ["fc"] if stage == "head" else ["layer4", "fc"]
    for name in trainable:
        for p in getattr(model, name).parameters():
            p.requires_grad = True
    return trainable


def set_train_mode(model, stage):
    """Train mode, but frozen blocks stay in eval() so BatchNorm statistics don't drift."""
    model.train()
    frozen = FROZEN_ALWAYS + (["layer4"] if stage == "head" else [])
    for name in frozen:
        getattr(model, name).eval()


# --------------------------------------------------------------------------- loops
def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None,
              use_amp=False, max_batches=None):
    training = optimizer is not None
    loss_sum, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for b, (x, y, _ids) in enumerate(loader):
            if max_batches and b >= max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(x)
                loss = criterion(out, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            loss_sum += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += y.size(0)
    return loss_sum / n, correct / n


def setup(args):
    root = Path(args.root).resolve()
    assert (root / "shared" / "config.json").is_file(), "Run from the project root (shared/ not found)"
    assert (root / "data" / "raw" / "train").is_dir(), "data/raw/train not found - copy the dataset first"
    sys.path.insert(0, str(root / "shared"))
    from dataset import verify_contract  # noqa: E402
    verify_contract(root / "shared")  # checks all 7 frozen fingerprints
    out = (Path(args.out) if args.out else Path(__file__).resolve().parents[1] / "results" / "resnet").resolve()
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return root, out, device


# --------------------------------------------------------------------------- train
def cmd_train(args):
    root, out, device = setup(args)
    from dataloaders import make_loader, seed_everything  # noqa: E402
    use_amp = device.type == "cuda"
    lrs = [float(v) for v in args.lrs.split(",")]
    dropouts = [float(v) for v in args.dropouts.split(",")]
    criterion = nn.CrossEntropyLoss()
    runs_dir = out / "runs"
    runs_dir.mkdir(exist_ok=True)
    config = {key: getattr(args, key) for key in (
        "arch", "head_epochs", "ft_epochs", "batch_size", "head_lr",
        "lrs", "dropouts", "weight_decay", "workers", "max_batches")}
    config_path = out / "training_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise SystemExit("Training configuration differs. Use a new --out directory.")
    else:
        if any(runs_dir.iterdir()):
            raise SystemExit("Existing runs without configuration. Use a new --out directory.")
        config_path.write_text(json.dumps(config, indent=2))

    for ft_lr, dp in itertools.product(lrs, dropouts):
        name = f"lr{ft_lr:g}_do{dp:g}"
        hist_path = runs_dir / name / "history.json"
        if hist_path.exists():
            print(f"[skip] {name} already finished")
            continue
        (runs_dir / name).mkdir(exist_ok=True)

        seed_everything(SEED)  # fresh seed + fresh loaders for every independent run
        kw = dict(batch_size=args.batch_size, normalization="imagenet", seed=SEED,
                  num_workers=args.workers, pin_memory=device.type == "cuda")
        train_loader = make_loader(root, "train", augment=True, **kw)   # augmentation: train only
        val_loader = make_loader(root, "val", augment=False, **kw)

        model = build_model(args.arch, dp).to(device)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        history, g_epoch, t_run = [], 0, time.time()

        for stage, n_epochs in (("head", args.head_epochs), ("finetune", args.ft_epochs)):
            trainable = configure_stage(model, stage)
            if stage == "head":
                groups = [{"params": model.fc.parameters(), "lr": args.head_lr}]
            else:  # new head learns 10x faster than the pretrained layer4
                groups = [{"params": model.layer4.parameters(), "lr": ft_lr},
                          {"params": model.fc.parameters(), "lr": ft_lr * 10}]
            opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 1))
            print(f"\n=== {name} | stage={stage} | trainable={trainable} ===")

            for _ in range(n_epochs):
                g_epoch += 1
                t0 = time.time()
                set_train_mode(model, stage)
                tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, opt, scaler,
                                            use_amp, args.max_batches)
                model.eval()
                va_loss, va_acc = run_epoch(model, val_loader, criterion, device,
                                            use_amp=use_amp, max_batches=args.max_batches)
                sched.step()
                ckpt = runs_dir / name / f"epoch_{g_epoch:02d}.pt"
                torch.save({"model": model.state_dict(), "epoch": g_epoch, "stage": stage,
                            "arch": args.arch, "dropout": dp, "ft_lr": ft_lr,
                            "val_loss": va_loss, "val_acc": va_acc}, ckpt)  # every epoch
                row = dict(run=name, stage=stage, epoch=g_epoch, ft_lr=ft_lr, dropout=dp,
                           head_lr=args.head_lr, weight_decay=args.weight_decay,
                           batch_size=args.batch_size, train_loss=tr_loss, train_acc=tr_acc,
                           val_loss=va_loss, val_acc=va_acc,
                           epoch_time_s=time.time() - t0, checkpoint=str(ckpt))
                history.append(row)
                (runs_dir / name / "history_progress.json").write_text(
                    json.dumps({"history": history}, indent=2))
                print(f"ep {g_epoch:02d} [{stage}] train {tr_loss:.4f}/{tr_acc:.4f} "
                      f"val {va_loss:.4f}/{va_acc:.4f} ({row['epoch_time_s']:.0f}s)")

        summary = {"total_train_time_s": time.time() - t_run, "history": history}
        hist_path.write_text(json.dumps(summary, indent=2))

    select_best(out)
    plot_curves(out)


def select_best(out):
    """Pick the best checkpoint over ALL runs/epochs using validation only."""
    rows = []
    for h in sorted((out / "runs").glob("*/history.json")):
        rows += json.loads(h.read_text())["history"]
    if not rows:
        raise SystemExit("No finished runs found")
    keys = list(rows[0].keys())
    with (out / "experiment_log.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    best = min(rows, key=lambda r: (-r["val_acc"], r["val_loss"]))  # max val acc, tie -> lowest val loss
    (out / "best.json").write_text(json.dumps(best, indent=2))
    print(f"\nBEST (validation): {best['run']} epoch {best['epoch']} "
          f"val_acc={best['val_acc']:.4f} -> {best['checkpoint']}")
    # compact per-run comparison table
    per_run = {}
    for r in rows:
        if r["run"] not in per_run or r["val_acc"] > per_run[r["run"]]["val_acc"]:
            per_run[r["run"]] = r
    with (out / "run_comparison.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "ft_lr", "dropout", "best_epoch", "best_val_acc", "val_loss"])
        for r in per_run.values():
            w.writerow([r["run"], r["ft_lr"], r["dropout"], r["epoch"],
                        f"{r['val_acc']:.4f}", f"{r['val_loss']:.4f}"])


def plot_curves(out):
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    for h in sorted((out / "runs").glob("*/history.json")):
        hist = json.loads(h.read_text())["history"]
        ep = [r["epoch"] for r in hist]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(ep, [r["train_loss"] for r in hist], label="train")
        ax[0].plot(ep, [r["val_loss"] for r in hist], label="val")
        ax[1].plot(ep, [r["train_acc"] for r in hist], label="train")
        ax[1].plot(ep, [r["val_acc"] for r in hist], label="val")
        switch = next((r["epoch"] for r in hist if r["stage"] == "finetune"), None)
        for a, t in zip(ax, ("Loss", "Accuracy")):
            if switch:
                a.axvline(switch - 0.5, ls="--", c="gray", label="start fine-tune")
            a.set_title(f"{h.parent.name} - {t}")
            a.set_xlabel("epoch")
            a.legend()
        fig.tight_layout()
        fig.savefig(figs / f"curves_{h.parent.name}.png", dpi=130)
        plt.close(fig)


# --------------------------------------------------------------------------- test
def require_full_run(out):
    config_path = out / "training_config.json"
    if not config_path.is_file():
        raise SystemExit("No full-run training configuration found. Train first in a fresh output directory.")
    config = json.loads(config_path.read_text())
    if config["max_batches"] is not None:
        raise SystemExit("Smoke-test checkpoints cannot be used for final evaluation.")
    expected = {(f"lr{float(lr):g}_do{float(dp):g}")
                for lr in config["lrs"].split(",") for dp in config["dropouts"].split(",")}
    for name in expected:
        path = out / "runs" / name / "history.json"
        if not path.is_file():
            raise SystemExit(f"Training not complete: {name}")
        rows = json.loads(path.read_text())["history"]
        if len(rows) != config["head_epochs"] + config["ft_epochs"]:
            raise SystemExit(f"Incomplete epoch history: {name}")
    if not (out / "best.json").is_file():
        raise SystemExit("No selected checkpoint. Finish training first.")


def cmd_val(args):
    root, out, device = setup(args)
    require_full_run(out)
    from dataloaders import make_loader, seed_everything
    best = json.loads((out / "best.json").read_text())
    ck = torch.load(best["checkpoint"], map_location=device, weights_only=True)
    model = build_model(ck["arch"], ck["dropout"], pretrained=False).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    seed_everything(SEED)
    loader = make_loader(root, "val", augment=False, batch_size=args.batch_size,
                         normalization="imagenet", seed=SEED, num_workers=args.workers)
    probabilities, labels, ids = [], [], []
    with torch.inference_mode():
        for images, y, image_ids in loader:
            logits = model(images.to(device))
            probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            labels.append(y.numpy())
            ids.extend(image_ids)
    probs = np.concatenate(probabilities).astype(np.float32)
    labels = np.concatenate(labels)
    with (root / "shared" / "val.csv").open(newline="", encoding="utf-8-sig") as f:
        expected_ids = [row["image_id"] for row in csv.DictReader(f)]
    if ids != expected_ids or probs.shape != (len(expected_ids), NUM_CLASSES):
        raise RuntimeError("Validation manifest order or probability shape mismatch")
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
        raise RuntimeError("Invalid class probabilities")
    ens = out / "ensemble_handoff"
    ens.mkdir(exist_ok=True)
    np.save(ens / "resnet_val_probabilities.npy", probs)
    np.save(ens / "resnet_val_labels.npy", labels)
    (ens / "resnet_val_image_ids.json").write_text(json.dumps(ids))
    idx_to_class = json.loads((root / "shared" / "idx_to_class.json").read_text(encoding="utf-8"))
    (ens / "class_order.json").write_text(json.dumps([idx_to_class[str(i)] for i in range(NUM_CLASSES)]))
    preds = probs.argmax(axis=1)
    metrics = {"validation_images": len(labels), "validation_accuracy": float(accuracy_score(labels, preds)),
               "validation_macro_f1": float(f1_score(labels, preds, average="macro",
                   labels=list(range(NUM_CLASSES)), zero_division=0)), "checkpoint": best["checkpoint"]}
    (out / "validation_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Validation probabilities exported: {probs.shape}")


def cmd_test(args):
    root, out, device = setup(args)
    require_full_run(out)
    from dataloaders import make_loader, seed_everything  # noqa: E402
    from dataset import FlowerDataset  # noqa: E402
    if (out / "test_metrics.json").exists() and not args.force:
        raise SystemExit("test_metrics.json exists - the test set is evaluated ONCE. Use --force only "
                         "if you changed nothing about the model selection.")
    best = json.loads((out / "best.json").read_text())
    ck = torch.load(best["checkpoint"], map_location=device, weights_only=True)
    model = build_model(ck["arch"], ck["dropout"], pretrained=False).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    seed_everything(SEED)
    loader = make_loader(root, "test", augment=False, batch_size=args.batch_size,
                         normalization="imagenet", seed=SEED, num_workers=args.workers)

    probs, labels, ids = [], [], []
    fwd_time, t_wall = 0.0, time.time()
    with torch.no_grad():
        x0 = next(iter(loader))[0][:2].to(device)  # warm-up (not counted)
        model(x0)
        for x, y, image_id in loader:
            x = x.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            logits = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            fwd_time += time.time() - t0
            probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
            labels.append(y.numpy())
            ids += list(image_id)
    wall = time.time() - t_wall
    probs, labels = np.concatenate(probs), np.concatenate(labels)
    preds = probs.argmax(1)
    n = len(labels)

    metrics = {
        "model": f"{ck['arch']} ({best['run']}, epoch {best['epoch']})",
        "selected_by": "validation accuracy (tie -> lowest val loss)",
        "val_acc_of_checkpoint": best["val_acc"],
        "test_images": n,
        "test_accuracy": float(accuracy_score(labels, preds)),
        "test_macro_f1": float(f1_score(labels, preds, average="macro", labels=list(range(NUM_CLASSES)),
                                        zero_division=0)),
        "inference_forward_ms_per_image": 1000 * fwd_time / n,
        "inference_total_s_forward_only": fwd_time,
        "inference_total_s_including_data_loading": wall,
        "device": str(device),
    }
    (out / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    # Artifacts for Sadek's ensemble: probabilities aligned by image_id, original class order 0..103
    ens = out / "ensemble_handoff"
    ens.mkdir(exist_ok=True)
    np.save(ens / "resnet_test_probabilities.npy", probs.astype(np.float32))
    np.save(ens / "resnet_test_labels.npy", labels)
    (ens / "resnet_test_image_ids.json").write_text(json.dumps(ids))
    idx_to_class = json.loads((root / "shared" / "idx_to_class.json").read_text(encoding="utf-8"))
    (ens / "class_order.json").write_text(json.dumps([idx_to_class[str(i)] for i in range(NUM_CLASSES)]))
    (ens / "NOTES.txt").write_text(
        f"ResNet probabilities. Shape (N={n}, 104), softmax, columns = class ids 0..103 "
        f"(shared/idx_to_class.json). Rows follow shared/test.csv order (image ids in the json).\n"
        f"Preprocessing: 224x224, bilinear resize, ImageNet mean/std, no augmentation.\n"
        f"Checkpoint: {best['checkpoint']} (selected on validation).\n")

    # predictions csv + confusion matrix + examples
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    with (out / "test_predictions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "true_id", "pred_id", "true_name", "pred_name", "confidence", "correct"])
        for i in range(n):
            w.writerow([ids[i], labels[i], preds[i], idx_to_class[str(labels[i])],
                        idx_to_class[str(preds[i])], f"{probs[i].max():.4f}", int(labels[i] == preds[i])])
    cm = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
    np.savetxt(out / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(np.log1p(cm), cmap="viridis")
    ax.set_title("ResNet - test confusion matrix (log1p counts)")
    ax.set_xlabel("predicted class id")
    ax.set_ylabel("true class id")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(figs / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    off = cm.copy()
    np.fill_diagonal(off, 0)
    top = np.dstack(np.unravel_index(np.argsort(-off.ravel())[:10], off.shape))[0]
    pairs = [{"true": idx_to_class[str(t)], "predicted": idx_to_class[str(p)], "count": int(off[t, p])}
             for t, p in top if off[t, p] > 0]
    (out / "top_confusions.json").write_text(json.dumps(pairs, indent=2))
    print("Top confusions:", json.dumps(pairs, indent=2))

    ds = FlowerDataset(root, "test", transform=None, return_image_id=True)
    id_to_row = {r["image_id"]: i for i, r in enumerate(ds.records)}
    rng = np.random.default_rng(SEED)
    ok = np.flatnonzero(preds == labels)
    bad = np.flatnonzero(preds != labels)
    picks = list(rng.choice(ok, min(6, len(ok)), replace=False)) + \
        list(rng.choice(bad, min(6, len(bad)), replace=False))
    fig, axes = plt.subplots(2, 6, figsize=(18, 7))
    for a, i in zip(axes.ravel(), picks):
        img, _, _ = ds[id_to_row[ids[i]]]
        a.imshow(img)
        a.axis("off")
        a.set_title(f"true: {idx_to_class[str(labels[i])]}\npred: {idx_to_class[str(preds[i])]}",
                    fontsize=8, color="green" if preds[i] == labels[i] else "red")
    fig.tight_layout()
    fig.savefig(figs / "example_predictions.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- cli
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["train", "val", "test"])
    p.add_argument("--root", default=str(Path(__file__).resolve().parents[2] / "Shared_Data_Pipeline"))
    p.add_argument("--out", default=None)
    p.add_argument("--arch", default="resnet50", choices=["resnet18", "resnet34", "resnet50"])
    p.add_argument("--head-epochs", type=int, default=3)
    p.add_argument("--ft-epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--lrs", default="1e-4,3e-4", help="fine-tune LRs to compare")
    p.add_argument("--dropouts", default="0.0,0.3", help="extra hyperparameter to compare")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--max-batches", type=int, default=None, help="dry-run: limit batches per epoch")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    if args.head_epochs < 1 or args.ft_epochs < 1 or args.batch_size < 1:
        p.error("Epoch counts and batch size must be positive")
    if args.max_batches is not None and args.max_batches < 1:
        p.error("--max-batches must be positive")
    {"train": cmd_train, "val": cmd_val, "test": cmd_test}[args.command](args)


if __name__ == "__main__":
    main()