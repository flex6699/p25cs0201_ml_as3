"""
Q2 -- CNN vs MLP: what exactly is the convolutional model using?

(a) One CNN and one MLP are compared under a fairness criterion that is fixed
    *before* the final numbers are read (see FAIRNESS below).  The proposed
    reason for the gap is then stated as a falsifiable claim.

(b) The pixel values are kept but the spatial arrangement is destroyed with a
    single fixed permutation of the 1024 positions, applied to the training,
    validation and test images alike.  Both models are retrained from scratch.
    Prediction recorded before running: the MLP is exactly invariant to this
    operation (up to optimisation noise), the CNN loses most of its advantage.

(c) Part (b) shows the CNN needs spatial structure, but not *which* part of
    the image it reads.  Two explanations remain:
      E_object  -- the CNN decides mainly from the object itself, which in
                   CIFAR-10 almost always sits near the image centre;
      E_context -- the CNN relies substantially on the surroundings
                   (sky, water, road, grass) spread over the whole frame.
    They make opposite predictions for an area-matched occlusion test: hide a
    centred square or an outer border ring that covers the *same number of
    pixels* (filled with the training mean colour), at five sizes from ~12% to
    ~53% of the image.  E_object predicts that centre occlusion hurts far more
    than border occlusion of equal area; E_context predicts comparable damage,
    or more damage from the border.  The clean-trained models are evaluated
    (no retraining), and the analysis covers accuracy, confidence, calibration
    (ECE), confidence of correct vs wrong predictions, per-class accuracy and
    the most confident errors.

Outputs: results/q2/
"""

from __future__ import annotations

import numpy as np
import torch

import common as C
import config
import shared_models as SM

FAIRNESS = {
    "criterion": (
        "The comparison is fair if the two models differ only in the way they "
        "connect pixels to features. Everything that could otherwise explain a "
        "difference is equalised: (i) trainable parameter count matched to "
        "within 5%, (ii) identical optimiser, weight decay, gradient clipping, "
        "batch size, number of epochs and cosine schedule, (iii) identical data "
        "split and identical augmentation applied in the original pixel space, "
        "(iv) the learning rate of each family selected from the same grid on "
        "the same validation split, (v) the test set used once, after all "
        "choices are frozen."),
    "declared_before_results": True,
    "claim_to_test": (
        "The CNN wins because weight sharing over local neighbourhoods lets it "
        "use the spatial arrangement of pixels, which the MLP cannot use at all."),
    "prediction_for_part_b": (
        "Under a fixed pixel permutation the MLP's accuracy is unchanged (its "
        "first layer can absorb any fixed permutation by permuting its columns), "
        "while the CNN loses most of the margin it had over the MLP."),
}


# ---------------------------------------------------------------------------


def eval_condition(model, data, device, transform, name, rows, images_for_grid=None):
    pipe = C.Pipeline(data.mean, data.std, augment=False, transform=transform)
    acc, loss, logits = C.evaluate(model, data.xte, data.yte, pipe, device,
                                   return_outputs=True)
    st = C.softmax_stats(logits, data.yte)
    rows.append({"condition": name, "test_acc": round(acc, 4), "test_loss": round(loss, 4),
                 **{k: round(v, 4) for k, v in st.items() if k != "accuracy"}})
    return acc, logits


# ---------------------------------------------------------------------------


def parts_ab(data, device, bud, args, out):
    C.banner("Q2(a,b)  matched CNN vs MLP, clean and permuted pixels")
    mlp_fac, cnn_fac, pair_info = SM.build_matched_pair()
    print(f"  matched pair: MLP {C.fmt_params(pair_info['mlp_params'])} "
          f"vs CNN {C.fmt_params(pair_info['cnn_params'])} "
          f"(ratio {pair_info['param_ratio_cnn_over_mlp']})")

    perm = C.FixedPermutation(config.PERM_SEED)
    table, histories, store = [], {}, {}
    for tag, factory, transform, label in [
        ("mlp_matched_clean", mlp_fac, None, "MLP / clean"),
        ("cnn_matched_clean", cnn_fac, None, "CNN / clean"),
        ("mlp_matched_perm", mlp_fac, perm, "MLP / permuted"),
        ("cnn_matched_perm", cnn_fac, perm, "CNN / permuted"),
    ]:
        model, hist, meta = SM.get_or_train(
            tag, factory, data, device, bud, args, transform=transform,
            lr_key="mlp_family" if "mlp" in tag else "cnn_family")
        pipe = C.Pipeline(data.mean, data.std, transform=transform)
        te_acc, te_loss, logits = C.evaluate(model, data.xte, data.yte, pipe, device,
                                             return_outputs=True)
        va_acc = meta["best_val_acc"]
        table.append({
            "model": label.split(" / ")[0], "input": label.split(" / ")[1],
            "architecture": (f"MLP {'-'.join(map(str, model.hidden))}"
                             if hasattr(model, "hidden") else f"CNN width {model.width}"),
            "params": meta["params"], "lr": meta["lr"], "epochs": meta["epochs"],
            "train_acc": round(hist[-1]["train_acc"], 4) if hist else None,
            "val_acc": round(va_acc, 4), "test_acc": round(te_acc, 4),
            **{k: round(v, 4) for k, v in C.softmax_stats(logits, data.yte).items()
               if k in ("mean_confidence", "ece")},
        })
        histories[label] = hist
        store[tag] = {"model": model, "logits": logits, "test_acc": te_acc}
        print(f"  {label:16s} val={va_acc:.4f} test={te_acc:.4f}")

    C.save_rows(table, out / "ab_model_table.csv")
    C.plot_histories(histories, path=out / "ab_curves.png",
                     title="Q2(a,b) matched models, clean vs permuted pixels")

    a = {k: store[k]["test_acc"] for k in store}
    analysis = {
        "fairness": FAIRNESS,
        "matched_pair": pair_info,
        "test_accuracy": a,
        "clean_gap_cnn_minus_mlp": round(a["cnn_matched_clean"] - a["mlp_matched_clean"], 4),
        "permuted_gap_cnn_minus_mlp": round(a["cnn_matched_perm"] - a["mlp_matched_perm"], 4),
        "mlp_change_under_permutation": round(a["mlp_matched_perm"] - a["mlp_matched_clean"], 4),
        "cnn_change_under_permutation": round(a["cnn_matched_perm"] - a["cnn_matched_clean"], 4),
        "fraction_of_cnn_margin_removed_by_permutation": None,
    }
    margin = analysis["clean_gap_cnn_minus_mlp"]
    if abs(margin) > 1e-9:
        analysis["fraction_of_cnn_margin_removed_by_permutation"] = round(
            (margin - analysis["permuted_gap_cnn_minus_mlp"]) / margin, 4)
    C.save_json(analysis, out / "ab_results.json")
    print(f"  clean gap   CNN-MLP = {analysis['clean_gap_cnn_minus_mlp']:+.4f}")
    print(f"  permuted gap CNN-MLP = {analysis['permuted_gap_cnn_minus_mlp']:+.4f}")
    return store, analysis


# ---------------------------------------------------------------------------


def occlusion_pairs(fill):
    """Border rings and the centred squares whose pixel count matches them best."""
    pairs = []
    for r in config.OCCLUSION_RINGS:
        border = C.BorderOcclude(r, fill)
        side = min(range(1, 33), key=lambda s: abs(s * s - border.n_pixels))
        pairs.append((C.CenterOcclude(side, fill), border))
    return pairs


def part_c(data, device, bud, args, out, store):
    C.banner("Q2(c)  object or context?  area-matched centre vs border occlusion")
    cnn = store["cnn_matched_clean"]["model"]
    mlp = store["mlp_matched_clean"]["model"]
    pairs = occlusion_pairs(data.mean)

    conditions = [("clean", None, 0, 0.0)]
    for centre, border in pairs:
        conditions.append((f"centre {centre.side}x{centre.side}", centre,
                           centre.n_pixels, centre.n_pixels / 1024))
        conditions.append((f"border ring {border.ring}px", border,
                           border.n_pixels, border.n_pixels / 1024))

    rows, logits_by = [], {}
    for model_name, model in (("CNN", cnn), ("MLP", mlp)):
        for name, tr, npix, frac in conditions:
            r = []
            _, lg = eval_condition(model, data, device, tr, name, r)
            r[0].update({"model": f"{model_name} (trained clean)",
                         "region": "none" if tr is None else name.split()[0],
                         "occluded_pixels": npix, "occluded_fraction": round(frac, 4)})
            rows.append(r[0])
            logits_by[(model_name, name)] = lg
            if model_name == "CNN":
                print(f"  CNN  {name:20s} ({frac:5.1%})  acc={r[0]['test_acc']:.4f} "
                      f"conf={r[0]['mean_confidence']:.3f} ece={r[0]['ece']:.3f}")
    C.save_rows(rows, out / "c_occlusion_table.csv")

    def row(model_name, cond):
        return next(r for r in rows if r["model"].startswith(model_name) and r["condition"] == cond)

    # ---- paired comparison at equal occluded area --------------------------
    paired = []
    for centre, border in pairs:
        cn, bn = f"centre {centre.side}x{centre.side}", f"border ring {border.ring}px"
        for m in ("CNN", "MLP"):
            rc, rb = row(m, cn), row(m, bn)
            paired.append({"model": m,
                           "centre_condition": cn, "centre_pixels": centre.n_pixels,
                           "border_condition": bn, "border_pixels": border.n_pixels,
                           "centre_acc": rc["test_acc"], "border_acc": rb["test_acc"],
                           "border_minus_centre_acc": round(rb["test_acc"] - rc["test_acc"], 4),
                           "centre_conf": rc["mean_confidence"], "border_conf": rb["mean_confidence"],
                           "centre_ece": rc["ece"], "border_ece": rb["ece"]})
    C.save_rows(paired, out / "c_paired_centre_vs_border.csv")

    # ---- plot: accuracy and confidence vs occluded fraction ---------------
    plt = C._plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150)
    for ax, m in zip(axes, ("CNN", "MLP")):
        clean = row(m, "clean")
        for region, style in (("centre", "o-"), ("border", "s-")):
            sub = [r for r in rows if r["model"].startswith(m) and r["region"] == region]
            fx = [0.0] + [r["occluded_fraction"] for r in sub]
            ax.plot(fx, [clean["test_acc"]] + [r["test_acc"] for r in sub], style,
                    label=f"{region}: accuracy")
            ax.plot(fx, [clean["mean_confidence"]] + [r["mean_confidence"] for r in sub],
                    style.replace("-", "--"), alpha=0.6, label=f"{region}: mean confidence")
        ax.axhline(0.1, color="red", lw=0.8, ls=":", label="chance")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("fraction of pixels occluded")
        ax.set_ylabel("test accuracy / confidence")
        ax.set_title(f"{m} (trained on clean images)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Q2(c) area-matched centre vs border occlusion", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "c_occlusion_curves.png")
    plt.close(fig)
    print(f"[plot] {out/'c_occlusion_curves.png'}")

    # ---- confidence histograms, per-class accuracy, confusion -------------
    mid_c, mid_b = pairs[len(pairs) // 2]
    key = ["clean", f"centre {mid_c.side}x{mid_c.side}", f"border ring {mid_b.ring}px"]
    fig, axes = plt.subplots(1, len(key), figsize=(4.0 * len(key), 3.2), dpi=150)
    per_class, cms = {}, {}
    for ax, name in zip(np.atleast_1d(axes), key):
        p = torch.softmax(logits_by[("CNN", name)].float(), 1)
        conf, pred = p.max(1)
        ok = pred == data.yte
        ax.hist(conf[ok].numpy(), bins=20, alpha=0.6, label="correct", density=True)
        ax.hist(conf[~ok].numpy(), bins=20, alpha=0.6, label="wrong", density=True)
        ax.set_title(f"CNN, {name}\nacc={ok.float().mean():.3f}", fontsize=9)
        ax.set_xlabel("max softmax probability")
        ax.legend(fontsize=7)
        per_class[name] = C.per_class_accuracy(pred, data.yte)
        cms[name] = C.confusion(pred, data.yte).tolist()
        C.plot_matrix(np.array(cms[name]), out / f"c_confusion_{key.index(name)}_{name.split()[0]}.png",
                      xlabels=config.CLASS_NAMES, ylabels=config.CLASS_NAMES,
                      title=f"CNN confusion, {name}", xlabel="predicted", ylabel="true")
    fig.tight_layout()
    fig.savefig(out / "c_confidence_hist.png")
    plt.close(fig)
    print(f"[plot] {out/'c_confidence_hist.png'}")

    pc_rows = [{"class": cname,
                **{f"acc_{n}": round(float(per_class[n][i]), 4) for n in key},
                "drop_centre": round(float(per_class[key[0]][i] - per_class[key[1]][i]), 4),
                "drop_border": round(float(per_class[key[0]][i] - per_class[key[2]][i]), 4)}
               for i, cname in enumerate(config.CLASS_NAMES)]
    C.save_rows(pc_rows, out / "c_per_class_occlusion.csv")

    # most confident CNN errors under the mid-size centre occlusion
    p = torch.softmax(logits_by[("CNN", key[1])].float(), 1)
    conf, pred = p.max(1)
    wrong = (pred != data.yte).nonzero().flatten()
    order = wrong[conf[wrong].argsort(descending=True)][:16]
    imgs = mid_c(data.xte[order].float() / 255.0)
    C.plot_image_grid([imgs[i] for i in range(len(order))],
                      [f"{config.CLASS_NAMES[data.yte[j]]}->{config.CLASS_NAMES[pred[j]]}\n"
                       f"p={conf[j]:.2f}" for j in order],
                      out / "c_confident_errors_centre.png", ncol=8,
                      suptitle=f"Q2(c) most confident CNN errors, {key[1]} occlusion")

    cnn_pairs = [r for r in paired if r["model"] == "CNN"]
    summary = {
        "explanations": {
            "E_object": "the CNN decides mainly from the object near the image centre",
            "E_context": "the CNN relies substantially on the surrounding context",
        },
        "prediction": ("E_object: centre accuracy << border accuracy at equal area; "
                       "E_context: centre accuracy >= border accuracy"),
        "occlusion_fill": "training-split mean colour (per channel)",
        "paired_results": paired,
        "cnn_mean_border_minus_centre_acc": round(float(np.mean(
            [r["border_minus_centre_acc"] for r in cnn_pairs])), 4),
        "cnn_pairs_where_centre_hurts_more": int(sum(r["border_minus_centre_acc"] > 0
                                                     for r in cnn_pairs)),
        "n_pairs": len(cnn_pairs),
        "per_class_accuracy": pc_rows,
        "class_names": config.CLASS_NAMES,
    }
    C.save_json(summary, out / "c_results.json")
    print(f"  CNN border-minus-centre accuracy, mean over sizes: "
          f"{summary['cnn_mean_border_minus_centre_acc']:+.4f}")
    return summary


# ---------------------------------------------------------------------------


def main():
    ap = C.base_argparser("Q2: CNN vs MLP and what the CNN uses")
    ap.add_argument("--only", choices=["ab", "c"], default=None)
    args = ap.parse_args()
    bud = C.budget(args)
    out = C.qdir("q2")
    device = C.get_device()
    C.set_seed(args.seed)
    data = C.Cifar(seed=args.seed)

    store, analysis = parts_ab(data, device, bud, args, out)
    res = {"ab": analysis}
    if args.only != "ab":
        res["c"] = part_c(data, device, bud, args, out, store)
    C.save_json({"mode": args.mode, "seed": args.seed, "results": res}, out / "q2_summary.json")
    C.banner("Q2 done -> results/q2/")


if __name__ == "__main__":
    main()
