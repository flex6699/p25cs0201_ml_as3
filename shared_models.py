"""
shared_models.py -- the two reference classifiers that several questions reuse.

Q1(a) needs a CNN control, Q2(a) needs the same CNN, Q3(b) needs a *fixed*
CNN classifier, and Q4 needs the encoder trained in Q3.  Training them twice
would make the comparisons incomparable, so they are trained once, cached in
results/shared/ and loaded everywhere else.  The report must state which
question introduced each one (Q1(a) introduces both classifiers).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

import common as C
import config


# ---------------------------------------------------------------------------


def build_matched_pair(target=config.MATCHED_PARAMS):
    """An MLP and a CNN whose parameter counts are matched as closely as the
    two families allow.  Returns (mlp_factory, cnn_factory, info)."""
    mlp = C.mlp_for_budget(target, depth=2, taper=0.5, dropout=0.0, batchnorm=True)
    cnn = C.cnn_for_budget(target, dropout=0.1)
    info = {
        "target_params": int(target),
        "mlp_hidden": list(mlp.hidden),
        "mlp_params": C.count_params(mlp),
        "cnn_width": cnn.width,
        "cnn_params": C.count_params(cnn),
    }
    info["param_ratio_cnn_over_mlp"] = round(info["cnn_params"] / info["mlp_params"], 4)
    return (lambda: C.mlp_for_budget(target, depth=2, taper=0.5, dropout=0.0, batchnorm=True),
            lambda: C.cnn_for_budget(target, dropout=0.1),
            info)


def _history_path(name):
    return C.SHARED() / f"history_{name}.csv"


def get_or_train(name, factory, data, device, bud, args, *, transform=None,
                 augment=True, lr_key=None, lr_grid=None):
    """
    Train `factory()` once and cache it.  Returns (model, history, meta).
    History is reloaded from CSV when the checkpoint is reused.
    """
    model = factory()
    if not args.force:
        meta = C.load_ckpt(model, name, device)
        if meta is not None:
            hist = []
            hp = _history_path(name)
            if hp.exists():
                import csv as _csv
                with open(hp) as fh:
                    for row in _csv.DictReader(fh):
                        hist.append({k: (float(v) if v not in ("", None) else None)
                                     for k, v in row.items()})
            return model.to(device), hist, meta

    C.set_seed(args.seed)
    model = factory()
    lr = config.DEFAULT_LR
    lr_trials = []
    if bud["lr_search"]:
        lr, lr_trials = C.select_lr(factory, data, device,
                                    grid=lr_grid or config.DEFAULT_LR_GRID,
                                    epochs=bud["lr_search_epochs"],
                                    batch_size=bud["batch_size"],
                                    train_transform=transform, augment=augment,
                                    tag=name, cache_key=lr_key or name)
    C.set_seed(args.seed)
    model = factory()
    model, hist = C.train_classifier(
        model, data, device, epochs=bud["epochs_cls"], lr=lr,
        batch_size=bud["batch_size"], train_transform=transform,
        augment=augment, tag=name, seed=args.seed)
    meta = {
        "name": name,
        "params": C.count_params(model),
        "lr": lr,
        "lr_trials": lr_trials,
        "epochs": bud["epochs_cls"],
        "batch_size": bud["batch_size"],
        "augment": augment,
        "transform": getattr(transform, "name", "clean"),
        "optimiser": config.OPTIM,
        "best_val_acc": max(h["val_acc"] for h in hist),
        "final_val_acc": hist[-1]["val_acc"],
        "final_train_acc": hist[-1]["train_acc"],
    }
    C.save_rows(hist, _history_path(name))
    C.save_ckpt(model, name, meta)
    (C.SHARED() / f"meta_{name}.json").write_text(json.dumps(meta, indent=2, default=str))
    return model, hist, meta
