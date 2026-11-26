"""
Q1 -- Why an MLP is weak on CIFAR-10, and when it starts memorising.

Part (a)  Two competing explanations for the MLP's poor accuracy:
            H_capacity : the MLP is simply too small / underfits.
            H_structure: the MLP throws away spatial structure (no locality,
                         no weight sharing), so the information it can use is
                         weaker than what a convolutional model can use.
          They are separated by two measurements taken under one shared budget:
            (1) a capacity ladder (0.3M -> 16M parameters).  If H_capacity is
                the reason, validation accuracy must keep climbing with size.
            (2) a fixed permutation of the 1024 pixel positions, applied
                identically to train/val/test.  An MLP that ignores spatial
                structure must be *invariant* to it; a CNN must collapse.
          Train accuracy is logged throughout, which also rules out a third
          explanation (an optimisation failure).

Part (b)  A high-capacity MLP is trained on 45k images of which 50% carry
          uniformly random labels, with no augmentation and no weight decay,
          so nothing prevents memorisation.  Three quantities are tracked every
          epoch: accuracy on the clean-label part of the training set, accuracy
          on the noisy-label part *with respect to its corrupted label*
          (= memorisation), and clean validation accuracy.  A control run on
          100% random labels shows the capacity really is sufficient to fit
          data that cannot generalise.

Outputs: results/q1/
"""

from __future__ import annotations

import json
import numpy as np
import torch

import common as C
import config
import shared_models as SM


# ---------------------------------------------------------------------------
#  Part (a)
# ---------------------------------------------------------------------------


def part_a(data, device, bud, args, out):
    C.banner("Q1(a)  capacity ladder vs. destroyed spatial structure")

    fairness = {
        "statement": ("Every model in this comparison is trained with the identical "
                      "recipe; only the quantity under study (parameter count, or the "
                      "presence of the pixel permutation) is allowed to change."),
        "controlled": {
            "optimiser": config.OPTIM,
            "epochs": bud["epochs_cls"],
            "batch_size": bud["batch_size"],
            "augmentation": "random crop (pad 4, reflect) + horizontal flip, "
                            "applied before the pixel transform",
            "lr_selection": ("same grid %s, searched on the validation split only, "
                             "one search per model family" % config.DEFAULT_LR_GRID)
            if bud["lr_search"] else f"fixed lr={config.DEFAULT_LR} for every model",
            "data": "identical 45k/5k stratified split, seed %d" % config.SEED,
            "model_selection": "validation accuracy only; the test set is touched once",
        },
    }

    perm = C.FixedPermutation(config.PERM_SEED)
    rows, histories, models_meta = [], {}, {}

    # ---- (a.1) capacity ladder -------------------------------------------
    for target in config.MLP_PARAM_LADDER:
        # the rung that coincides with the Q2 fairness target *is* the model used
        # in Q2(a); train it once and reuse the checkpoint in both questions.
        name = ("mlp_matched_clean" if abs(target - config.MATCHED_PARAMS) < 1e-6
                else f"mlp_{target/1e6:.2f}M".replace(".", "p"))
        factory = (lambda t=target: C.mlp_for_budget(t, depth=2, taper=0.5,
                                                     dropout=0.0, batchnorm=True))
        probe = factory()
        model, hist, meta = SM.get_or_train(name, factory, data, device, bud, args,
                                            lr_key="mlp_family")
        histories[f"MLP {C.fmt_params(meta['params'])}"] = hist
        te_acc, te_loss = C.evaluate(model, data.xte, data.yte,
                                     C.Pipeline(data.mean, data.std), device)
        te_pipe = C.Pipeline(data.mean, data.std)
        rows.append({"model": "MLP", "variant": "clean pixels",
                     "hidden": "-".join(map(str, probe.hidden)),
                     "params": meta["params"], "lr": meta["lr"],
                     "train_acc": round(hist[-1]["train_acc"], 4),
                     "best_val_acc": round(meta["best_val_acc"], 4),
                     "test_acc": round(te_acc, 4)})
        models_meta[name] = dict(meta, test_acc=te_acc)
        print(f"  {name}: params={C.fmt_params(meta['params'])} "
              f"val={meta['best_val_acc']:.4f} test={te_acc:.4f}")
        del model

    # ---- (a.2) structure test: same MLP on permuted pixels ---------------
    mlp_fac, cnn_fac, pair_info = SM.build_matched_pair()
    for tag, factory, transform in [
        ("mlp_matched_clean", mlp_fac, None),
        ("mlp_matched_perm", mlp_fac, perm),
        ("cnn_matched_clean", cnn_fac, None),
        ("cnn_matched_perm", cnn_fac, perm),
    ]:
        model, hist, meta = SM.get_or_train(tag, factory, data, device, bud, args,
                                            transform=transform,
                                            lr_key="mlp_family" if "mlp" in tag else "cnn_family")
        pipe = C.Pipeline(data.mean, data.std, transform=transform)
        te_acc, _ = C.evaluate(model, data.xte, data.yte, pipe, device)
        histories[tag] = hist
        rows.append({"model": "MLP" if "mlp" in tag else "CNN",
                     "variant": "permuted pixels" if transform is not None else "clean pixels",
                     "hidden": "-".join(map(str, model.hidden)) if hasattr(model, "hidden")
                               else f"width {model.width}",
                     "params": meta["params"], "lr": meta["lr"],
                     "train_acc": round(hist[-1]["train_acc"], 4),
                     "best_val_acc": round(meta["best_val_acc"], 4),
                     "test_acc": round(te_acc, 4)})
        models_meta[tag] = meta | {"test_acc": te_acc}
        print(f"  {tag}: val={meta['best_val_acc']:.4f} test={te_acc:.4f}")
        del model

    # the matched MLP appears both as a rung of the ladder and as the Q2 model
    seen, dedup = set(), []
    for r in rows:
        key = (r["model"], r["variant"], r["params"])
        if key in seen:
            continue
        seen.add(key)
        dedup.append(r)
    rows = dedup
    C.save_rows(rows, out / "a_models_table.csv")
    C.plot_histories({k: v for k, v in histories.items() if k.startswith("MLP ")},
                     path=out / "a_capacity_curves.png",
                     title="Q1(a) MLP capacity ladder - train (solid) / val (dashed)")
    C.plot_histories({k: v for k, v in histories.items() if "matched" in k},
                     path=out / "a_permutation_curves.png",
                     title="Q1(a) matched MLP / CNN, clean vs. permuted pixels")

    acc = {f"{m['name']}": m.get("test_acc") for m in models_meta.values() if "test_acc" in m}
    verdict = {
        "capacity_ladder_test_acc": {r["hidden"]: r["test_acc"] for r in rows
                                     if r["model"] == "MLP" and r["variant"] == "clean pixels"},
        "mlp_clean_vs_permuted": {"clean": acc.get("mlp_matched_clean"),
                                  "permuted": acc.get("mlp_matched_perm")},
        "cnn_clean_vs_permuted": {"clean": acc.get("cnn_matched_clean"),
                                  "permuted": acc.get("cnn_matched_perm")},
    }
    if acc.get("mlp_matched_clean") is not None:
        verdict["mlp_permutation_drop"] = round(acc["mlp_matched_clean"] - acc["mlp_matched_perm"], 4)
        verdict["cnn_permutation_drop"] = round(acc["cnn_matched_clean"] - acc["cnn_matched_perm"], 4)
        verdict["structure_value_at_matched_params"] = round(
            acc["cnn_matched_clean"] - acc["mlp_matched_clean"], 4)
    C.save_json({"fairness": fairness, "matched_pair": pair_info,
                 "rows": rows, "verdict": verdict, "models": models_meta},
                out / "a_results.json")
    return verdict


# ---------------------------------------------------------------------------
#  Part (b)
# ---------------------------------------------------------------------------


def make_noisy_labels(labels: torch.Tensor, fraction: float, seed: int, n_classes=10):
    """Replace `fraction` of the labels with a uniformly random *different* label."""
    g = torch.Generator().manual_seed(int(seed))
    n = len(labels)
    k = int(round(fraction * n))
    idx = torch.randperm(n, generator=g)[:k]
    new = labels.clone()
    shift = torch.randint(1, n_classes, (k,), generator=g)
    new[idx] = (labels[idx] + shift) % n_classes      # guaranteed different
    mask = torch.zeros(n, dtype=torch.bool)
    mask[idx] = True
    return new, mask


def part_b(data, device, bud, args, out):
    C.banner("Q1(b)  memorisation of random labels")

    noisy_labels, noisy_mask = make_noisy_labels(data.ytr, config.LABEL_NOISE_FRACTION,
                                                 config.NOISE_SEED)
    clean_mask = ~noisy_mask
    print(f"  corrupted {int(noisy_mask.sum())}/{len(noisy_mask)} training labels "
          f"({config.LABEL_NOISE_FRACTION:.0%})")

    # a deliberately over-parameterised MLP, no augmentation, no weight decay:
    # nothing in the setup prevents it from memorising the corrupted examples.
    factory = lambda: C.mlp_for_budget(16e6, depth=2, taper=0.5, dropout=0.0, batchnorm=True)
    model = factory()
    n_params = C.count_params(model)
    print(f"  MLP capacity: {C.fmt_params(n_params)} parameters for "
          f"{len(data.ytr)} training examples "
          f"({n_params/len(data.ytr):.0f} parameters per example)")

    pipe_eval = C.Pipeline(data.mean, data.std, augment=False)
    x_noisy, y_noisy_assigned = data.xtr[noisy_mask], noisy_labels[noisy_mask]
    y_noisy_true = data.ytr[noisy_mask]
    x_clean, y_clean = data.xtr[clean_mask], data.ytr[clean_mask]

    def ev(x, y):
        return lambda m: C.evaluate(m, x, y, pipe_eval, device, batch_size=1024)[0]

    extra = {
        "acc_noisy_assigned": ev(x_noisy, y_noisy_assigned),   # memorisation
        "acc_noisy_true": ev(x_noisy, y_noisy_true),           # generalisation on same images
        "acc_clean_train": ev(x_clean, y_clean),
    }

    old_wd = config.OPTIM["weight_decay"]
    config.OPTIM["weight_decay"] = 0.0                 # memorisation must not be regularised away
    C.set_seed(args.seed)
    model = factory()
    model, hist = C.train_classifier(
        model, data, device, epochs=bud["epochs_noise"], lr=config.DEFAULT_LR,
        batch_size=bud["batch_size"], augment=False, train_labels=noisy_labels,
        extra_eval=extra, tag="mlp_labelnoise", seed=args.seed, log_every=2)
    config.OPTIM["weight_decay"] = old_wd

    C.save_rows(hist, out / "b_labelnoise_history.csv")

    # ---- control: 100% random labels, same model, no augmentation --------
    C.banner("Q1(b)  control: 100% random labels (capacity check)")
    rnd_labels, _ = make_noisy_labels(data.ytr, 1.0, config.NOISE_SEED + 7)
    config.OPTIM["weight_decay"] = 0.0
    C.set_seed(args.seed)
    ctrl = factory()
    ctrl, ctrl_hist = C.train_classifier(
        ctrl, data, device, epochs=bud["epochs_noise"], lr=config.DEFAULT_LR,
        batch_size=bud["batch_size"], augment=False, train_labels=rnd_labels,
        tag="mlp_randomlabels", seed=args.seed, log_every=5)
    config.OPTIM["weight_decay"] = old_wd
    C.save_rows(ctrl_hist, out / "b_randomlabel_history.csv")

    # ---- derived quantities ---------------------------------------------
    val = np.array([h["val_acc"] for h in hist])
    mem = np.array([h["acc_noisy_assigned"] for h in hist])
    cln = np.array([h["acc_clean_train"] for h in hist])
    chance = 1.0 / 10
    peak_val_ep = int(val.argmax()) + 1
    # "memorisation onset": first epoch where fitting the corrupted labels is
    # clearly above what the true structure of the data could explain
    onset = next((i + 1 for i, v in enumerate(mem) if v > 2 * chance), None)
    half = next((i + 1 for i, v in enumerate(mem) if v > 0.5), None)
    summary = {
        "n_params": n_params,
        "params_per_training_example": round(n_params / len(data.ytr), 1),
        "label_noise_fraction": config.LABEL_NOISE_FRACTION,
        "epochs": len(hist),
        "peak_val_acc": float(val.max()),
        "peak_val_epoch": peak_val_ep,
        "val_acc_final": float(val[-1]),
        "val_drop_after_peak": float(val.max() - val[-1]),
        "memorisation_onset_epoch_2x_chance": onset,
        "memorisation_epoch_50pct": half,
        "noisy_assigned_acc_final": float(mem[-1]),
        "noisy_true_acc_final": float(hist[-1]["acc_noisy_true"]),
        "clean_train_acc_final": float(cln[-1]),
        "clean_train_acc_at_peak_val": float(cln[peak_val_ep - 1]),
        "memorisation_at_peak_val": float(mem[peak_val_ep - 1]),
        "random_label_control_final_train_acc": float(ctrl_hist[-1]["train_acc"]),
        "random_label_control_final_val_acc": float(ctrl_hist[-1]["val_acc"]),
        "conclusion_template": ("Useful structure is learned first if peak validation "
                                "accuracy occurs while accuracy on the corrupted labels "
                                "is still near chance."),
    }
    print(json.dumps(summary, indent=2))
    C.save_json(summary, out / "b_memorisation_summary.json")

    # ---- figure -----------------------------------------------------------
    plt = C._plt()
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    ep = [h["epoch"] for h in hist]
    ax.plot(ep, cln, label="train acc, clean-label half", lw=1.8)
    ax.plot(ep, mem, label="train acc, corrupted half (vs. assigned label)", lw=1.8)
    ax.plot(ep, [h["acc_noisy_true"] for h in hist],
            label="corrupted half (vs. true label)", lw=1.4, ls=":")
    ax.plot(ep, val, label="validation acc (clean labels)", lw=2.2, color="k")
    ax.plot(ep, [h["train_acc"] for h in ctrl_hist][:len(ep)],
            label="control: 100% random labels, train acc", lw=1.2, ls="--", color="gray")
    ax.axhline(chance, color="r", lw=0.8, ls=":", label="chance")
    ax.axvline(peak_val_ep, color="g", lw=0.9, ls="--", label=f"peak val (ep {peak_val_ep})")
    if half:
        ax.axvline(half, color="orange", lw=0.9, ls="--", label=f"50% memorised (ep {half})")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.set_title("Q1(b) structure is learned before the corrupted labels are memorised")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "b_memorisation.png")
    plt.close(fig)
    print(f"[plot] {out/'b_memorisation.png'}")
    return summary


# ---------------------------------------------------------------------------


def main():
    ap = C.base_argparser("Q1: MLP failure mode and memorisation")
    ap.add_argument("--only", choices=["a", "b"], default=None)
    args = ap.parse_args()
    bud = C.budget(args)
    out = C.qdir("q1")
    device = C.get_device()
    C.set_seed(args.seed)
    data = C.Cifar(seed=args.seed)

    res = {}
    if args.only in (None, "a"):
        res["a"] = part_a(data, device, bud, args, out)
    if args.only in (None, "b"):
        res["b"] = part_b(data, device, bud, args, out)
    C.save_json({"mode": args.mode, "seed": args.seed, "results": res}, out / "q1_summary.json")
    C.banner("Q1 done -> results/q1/")


if __name__ == "__main__":
    main()
