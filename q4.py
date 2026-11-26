"""
Q4 (bonus) -- SVMs and clustering on one fixed representation.

The representation is frozen before anything in this file runs: it is the
representation exported by Q3(c) (results/shared/features_q4.npz), i.e. the
candidate with the highest *validation* linear-probe accuracy among the AE
codes, the denoising-AE code and the penultimate features of the Q1(a) CNN.
Nothing here retrains an encoder, so (a), (b) and (c) all describe the same
geometry.

(a) C x kernel sweep: 6 values of C over 5 orders of magnitude x 4 kernels
    (linear, polynomial, RBF, sigmoid).  For every cell: training accuracy,
    validation accuracy and the fraction of training points that end up as
    support vectors.  Selection on validation only; one single test evaluation.
(b) The three hardest class pairs for the selected SVM on the test set, with
    their training support vectors, the test images closest to the pairwise
    decision boundary, and the geometry of the pair in the representation.
(c) Clustering of the same representation without labels, k chosen on
    train/validation, fitted on training codes, assigned to test codes, scored
    with ARI / NMI / contingency, and compared with the SVM class by class.

Outputs: results/q4/
"""

from __future__ import annotations

import json
import time
from itertools import combinations

import numpy as np
import torch

import common as C
import config


# ---------------------------------------------------------------------------


def load_representation(args, device):
    path = C.SHARED() / "features_q4.npz"
    if not path.exists():
        raise SystemExit("results/shared/features_q4.npz is missing -- run q3.py first "
                         "(it exports the fixed representation used by Q4).")
    z = np.load(path, allow_pickle=True)
    name = str(z["name"])
    print(f"[rep] fixed representation = {name}, dim = {z['ztr'].shape[1]}")
    return {k: z[k] for k in ("ztr", "ytr", "zva", "yva", "zte", "yte")}, name


def standardise(ztr, *others):
    mu, sd = ztr.mean(0, keepdims=True), ztr.std(0, keepdims=True) + 1e-8
    return [(ztr - mu) / sd] + [(o - mu) / sd for o in others]


def subsample(z, y, n, seed=config.SEED):
    if n >= len(y):
        return z, y, np.arange(len(y))
    rng = np.random.default_rng(seed)
    # stratified subsample so every class keeps the same share
    idx = []
    per = n // len(np.unique(y))
    for c in np.unique(y):
        ci = np.where(y == c)[0]
        idx.append(rng.choice(ci, size=min(per, len(ci)), replace=False))
    idx = np.sort(np.concatenate(idx))
    return z[idx], y[idx], idx


# ---------------------------------------------------------------------------
#  Part (a)
# ---------------------------------------------------------------------------

C_GRID = [1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2]
KERNELS = [
    ("linear", {}),
    ("poly", {"degree": 3, "gamma": "scale", "coef0": 1.0}),
    ("rbf", {"gamma": "scale"}),
    ("sigmoid", {"gamma": "scale", "coef0": 0.0}),
]


def part_a(rep, device, bud, args, out):
    from sklearn.svm import SVC
    C.banner("Q4(a)  C x kernel sweep")

    ztr_all, ytr_all = rep["ztr"], rep["ytr"]
    ztr, ytr, used_idx = subsample(ztr_all, ytr_all, bud["svm_train_n"], seed=args.seed)
    ztr, zva, zte = standardise(ztr, rep["zva"], rep["zte"])
    yva, yte = rep["yva"], rep["yte"]
    print(f"  sweep fitted on {len(ytr)} stratified training codes "
          f"(compute budget; stated in the report), validated on {len(yva)}")

    rows = []
    for kname, kw in KERNELS:
        for c in C_GRID:
            t0 = time.time()
            clf = SVC(C=c, kernel=kname, cache_size=800,
                      max_iter=args.svm_max_iter, **kw)
            clf.fit(ztr, ytr)
            n_sv = int(clf.n_support_.sum())
            tr_acc = float(clf.score(ztr, ytr))
            va_acc = float(clf.score(zva, yva))
            rows.append({"kernel": kname, "C": c,
                         "train_acc": round(tr_acc, 4), "val_acc": round(va_acc, 4),
                         "n_support_vectors": n_sv,
                         "sv_fraction": round(n_sv / len(ytr), 4),
                         "train_minus_val": round(tr_acc - va_acc, 4),
                         "fit_seconds": round(time.time() - t0, 1)})
            print(f"  {kname:8s} C={c:<8g} train={tr_acc:.4f} val={va_acc:.4f} "
                  f"SV={n_sv/len(ytr):.3f} ({rows[-1]['fit_seconds']}s)")
    C.save_rows(rows, out / "a_svm_sweep.csv")

    # one plot per kernel: validation accuracy and SV fraction against C
    plt = C._plt()
    fig, axes = plt.subplots(1, len(KERNELS), figsize=(4.0 * len(KERNELS), 3.4), dpi=150,
                             sharey=True)
    for ax, (kname, _) in zip(np.atleast_1d(axes), KERNELS):
        sub = [r for r in rows if r["kernel"] == kname]
        cs = [r["C"] for r in sub]
        ax.plot(cs, [r["train_acc"] for r in sub], "o-", label="train accuracy")
        ax.plot(cs, [r["val_acc"] for r in sub], "s-", label="validation accuracy")
        ax.plot(cs, [r["sv_fraction"] for r in sub], "^--", color="gray",
                label="support-vector fraction")
        ax.set_ylim(0, 1.02)           # all three quantities share one 0-1 axis
        ax.set_xscale("log")
        ax.set_title(kname)
        ax.set_xlabel("C")
        ax.grid(alpha=0.3)
        if ax is np.atleast_1d(axes)[0]:
            ax.set_ylabel("accuracy / fraction")
            ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("Q4(a) accuracy and support-vector fraction vs C", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "a_svm_sweep.png")
    plt.close(fig)
    print(f"[plot] {out/'a_svm_sweep.png'}")

    best = max(rows, key=lambda r: (r["val_acc"], -r["sv_fraction"]))
    print(f"  selected on validation: kernel={best['kernel']} C={best['C']}")

    # refit the selected configuration on the larger budget, then touch the test set once
    zf, yf, final_idx = subsample(ztr_all, ytr_all, bud["svm_final_n"], seed=args.seed + 1)
    # save both fixed subsets (indices into the 45k training split) for exact reproduction
    np.savez(C.SHARED() / "q4_svm_subsets.npz", sweep_idx=used_idx, final_idx=final_idx,
             sweep_seed=args.seed, final_seed=args.seed + 1)
    zf, zva_f, zte_f = standardise(zf, rep["zva"], rep["zte"])
    kw = dict(next(k for k in KERNELS if k[0] == best["kernel"])[1])
    final = SVC(C=best["C"], kernel=best["kernel"], cache_size=800,
                decision_function_shape="ovo", max_iter=args.svm_max_iter, **kw)
    t0 = time.time()
    final.fit(zf, yf)
    pred_te = final.predict(zte_f)
    te_acc = float((pred_te == yte).mean())
    cm = C.confusion(torch.tensor(pred_te), torch.tensor(yte))
    print(f"  FINAL SVM test accuracy = {te_acc:.4f}  "
          f"(fit on {len(yf)} codes, {time.time()-t0:.0f}s)")
    C.plot_matrix(cm, out / "a_svm_confusion.png", xlabels=config.CLASS_NAMES,
                  ylabels=config.CLASS_NAMES, title=f"Selected SVM, test confusion "
                  f"({best['kernel']}, C={best['C']}, acc={te_acc:.3f})",
                  xlabel="predicted", ylabel="true")

    res = {
        "sweep_rows": rows,
        "sweep_train_n": len(ytr),
        "selected": {"kernel": best["kernel"], "C": best["C"],
                     "val_acc": best["val_acc"], "sv_fraction": best["sv_fraction"]},
        "final": {"train_n": len(yf), "test_acc": te_acc,
                  "n_support_vectors": int(final.n_support_.sum()),
                  "sv_fraction": round(float(final.n_support_.sum()) / len(yf), 4),
                  "per_class_test_accuracy": C.per_class_accuracy(
                      torch.tensor(pred_te), torch.tensor(yte))},
        "confusion": cm.tolist(),
        "underfit_overfit_reading": {
            "lowest_C": {k: next(r for r in rows if r["kernel"] == k and r["C"] == C_GRID[0])
                         for k in [x[0] for x in KERNELS]},
            "highest_C": {k: next(r for r in rows if r["kernel"] == k and r["C"] == C_GRID[-1])
                          for k in [x[0] for x in KERNELS]},
        },
    }
    C.save_json(res, out / "a_results.json")
    state = {"model": final, "pred_te": pred_te, "cm": cm, "zf": zf, "yf": yf,
             "final_idx": final_idx, "zte": zte_f, "yte": yte, "test_acc": te_acc,
             "best": best}
    return state, res


# ---------------------------------------------------------------------------
#  Part (b)
# ---------------------------------------------------------------------------


def ovo_column(i, j, n_classes=10):
    """Index of the (i,j) one-vs-one column in sklearn's decision_function."""
    assert i < j
    k = 0
    for a in range(n_classes):
        for b in range(a + 1, n_classes):
            if (a, b) == (i, j):
                return k
            k += 1
    raise ValueError


def part_b(state, data, rep, out, n_pairs=3):
    C.banner("Q4(b)  the hardest class pairs for the selected SVM")
    cm, model = state["cm"], state["model"]
    pairs = C.hardest_pairs(cm, k=n_pairs)
    dec = model.decision_function(state["zte"])          # (n, 45) one-vs-one
    yte = state["yte"]
    pred = state["pred_te"]
    ztr_codes, ytr_codes = state["zf"], state["yf"]

    # support vectors of the final model, mapped back to training images
    sv_idx_local = model.support_                        # indices into zf / yf
    sv_global = state["final_idx"][sv_idx_local]         # indices into data.xtr

    rows, pair_details = [], {}
    for (i, j), count in pairs:
        col = ovo_column(i, j)
        sign = +1                                        # positive favours class i
        mask = np.isin(yte, [i, j])
        scores = dec[mask, col] * sign
        y_pair = yte[mask]
        pred_pair = pred[mask]
        err = float(((y_pair == i) & (pred_pair == j)).sum() +
                    ((y_pair == j) & (pred_pair == i)).sum()) / mask.sum()
        margin = np.abs(scores)
        near = np.argsort(margin)[:16]

        n_sv_i = int((ytr_codes[sv_idx_local] == i).sum())
        n_sv_j = int((ytr_codes[sv_idx_local] == j).sum())
        # geometry of the pair in the fixed representation
        zi, zj = ztr_codes[ytr_codes == i], ztr_codes[ytr_codes == j]
        ci, cj = zi.mean(0), zj.mean(0)
        sep = float(np.linalg.norm(ci - cj))
        spread = float(0.5 * (np.linalg.norm(zi - ci, axis=1).mean() +
                              np.linalg.norm(zj - cj, axis=1).mean()))
        rows.append({
            "class_a": config.CLASS_NAMES[i], "class_b": config.CLASS_NAMES[j],
            "symmetric_confusions": count,
            "pairwise_test_error": round(err, 4),
            "mean_abs_decision_value": round(float(margin.mean()), 4),
            "frac_test_within_margin_1": round(float((margin < 1).mean()), 4),
            "support_vectors_class_a": n_sv_i, "support_vectors_class_b": n_sv_j,
            "sv_fraction_of_pair": round((n_sv_i + n_sv_j) /
                                         float((ytr_codes == i).sum() + (ytr_codes == j).sum()), 4),
            "centroid_distance": round(sep, 3),
            "mean_within_class_radius": round(spread, 3),
            "separation_ratio": round(sep / spread, 3),
        })
        print(f"  {config.CLASS_NAMES[i]}/{config.CLASS_NAMES[j]}: "
              f"err={err:.3f} |score|={margin.mean():.3f} sep/spread={sep/spread:.3f}")

        # ---- figure: support vectors and near-boundary test images -------
        test_ids = np.where(mask)[0][near]
        panels, titles = [], []
        for c in (i, j):
            sel = sv_global[ytr_codes[sv_idx_local] == c][:8]
            for s in sel:
                panels.append(data.xtr[s].float() / 255.0)
                titles.append(f"SV: {config.CLASS_NAMES[c]}")
        for t in test_ids[:16]:
            panels.append(data.xte[t].float() / 255.0)
            sc = dec[t, col]
            titles.append(f"{config.CLASS_NAMES[yte[t]]}->{config.CLASS_NAMES[pred[t]]}\n"
                          f"f={sc:+.2f}")
        C.plot_image_grid(panels, titles,
                          out / f"b_pair_{config.CLASS_NAMES[i]}_{config.CLASS_NAMES[j]}.png",
                          ncol=8, suptitle=f"Q4(b) {config.CLASS_NAMES[i]} vs "
                          f"{config.CLASS_NAMES[j]}: training support vectors (top) and "
                          f"test images nearest the decision boundary (bottom)")
        # compact version for the report: 3 SVs per class + the 12 nearest test
        # images, 6 columns, large labels (readable at half-page width)
        short = {"automobile": "auto", "airplane": "plane"}
        nm = lambda k: short.get(config.CLASS_NAMES[int(k)], config.CLASS_NAMES[int(k)])
        panels, titles = [], []
        for c in (i, j):
            for s in sv_global[ytr_codes[sv_idx_local] == c][:3]:
                panels.append(data.xtr[s].float() / 255.0)
                titles.append(f"SV {nm(c)}")
        for t in test_ids[:12]:
            panels.append(data.xte[t].float() / 255.0)
            titles.append(f"{nm(yte[t])}→{nm(pred[t])}\n"
                          f"f={dec[t, col]:+.2f}")
        C.plot_image_grid(panels, titles,
                          out / f"b_pair_{config.CLASS_NAMES[i]}_{config.CLASS_NAMES[j]}_compact.png",
                          ncol=6, title_fontsize=12, panel_w=1.25, panel_h=1.62)
        pair_details[f"{config.CLASS_NAMES[i]}|{config.CLASS_NAMES[j]}"] = {
            "near_boundary_test_indices": test_ids.tolist(),
            "near_boundary_scores": [round(float(dec[t, col]), 4) for t in test_ids],
            "near_boundary_true": [config.CLASS_NAMES[int(yte[t])] for t in test_ids],
            "near_boundary_pred": [config.CLASS_NAMES[int(pred[t])] for t in test_ids],
        }

    # margin distribution of the hardest pair vs an easy pair
    easy = min([((a, b), int(cm[a, b] + cm[b, a])) for a, b in combinations(range(10), 2)],
               key=lambda t: t[1])
    plt = C._plt()
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    for (i, j), lab in [(pairs[0][0], "hardest"), (easy[0], "easiest")]:
        col = ovo_column(i, j)
        m = np.isin(yte, [i, j])
        ax.hist(dec[m, col], bins=40, alpha=0.55,
                label=f"{lab}: {config.CLASS_NAMES[i]} vs {config.CLASS_NAMES[j]}")
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("one-vs-one decision value")
    ax.set_ylabel("test images")
    ax.set_title("Q4(b) decision-value distributions")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "b_decision_values.png")
    plt.close(fig)
    print(f"[plot] {out/'b_decision_values.png'}")

    C.save_rows(rows, out / "b_hard_pairs.csv")
    C.save_json({"rows": rows, "details": pair_details}, out / "b_results.json")
    return rows


# ---------------------------------------------------------------------------
#  Part (c)
# ---------------------------------------------------------------------------


def part_c(state, rep, bud, args, out):
    from sklearn.cluster import KMeans, AgglomerativeClustering
    from sklearn.metrics import pairwise_distances_argmin
    from sklearn.mixture import GaussianMixture
    from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                                 silhouette_score)
    C.banner("Q4(c)  clustering the same fixed representation")

    ztr, yva = rep["ztr"], rep["yva"]
    ztr_s, zva_s, zte_s = standardise(ztr, rep["zva"], rep["zte"])
    ytr, yte = rep["ytr"], rep["yte"]
    n_fit = min(bud["cluster_fit_n"], len(ytr))
    zfit, yfit, _ = subsample(ztr_s, ytr, n_fit, seed=args.seed)
    rng = np.random.default_rng(args.seed)

    ks = [5, 10, 15, 20, 30, 40]
    rows = []
    for method in ["kmeans", "gmm", "ward"]:
        for k in ks:
            if method == "ward" and n_fit > 20000:
                zsub, _, _ = subsample(zfit, yfit, 10000, seed=args.seed)
            else:
                zsub = zfit
            t0 = time.time()
            if method == "kmeans":
                mdl = KMeans(n_clusters=k, n_init=10, random_state=args.seed).fit(zfit)
                lab_fit, lab_val = mdl.labels_, mdl.predict(zva_s)
            elif method == "gmm":
                mdl = GaussianMixture(n_components=k, covariance_type="diag",
                                      random_state=args.seed, max_iter=200).fit(zfit)
                lab_fit, lab_val = mdl.predict(zfit), mdl.predict(zva_s)
            else:
                mdl = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(zsub)
                lab_fit = mdl.labels_
                # Ward has no predict: assign by nearest cluster centroid
                cents = np.stack([zsub[lab_fit == c].mean(0) for c in range(k)])
                lab_val = pairwise_distances_argmin(zva_s, cents)
            z_for_sil = zsub if method == "ward" else zfit
            sil_idx = rng.choice(len(z_for_sil), min(5000, len(z_for_sil)), replace=False)
            try:
                sil = float(silhouette_score(z_for_sil[sil_idx], lab_fit[sil_idx]))
            except Exception:
                sil = float("nan")
            rows.append({"method": method, "k": k,
                         "silhouette_train": round(sil, 4),
                         "val_ari": round(float(adjusted_rand_score(yva, lab_val)), 4),
                         "val_nmi": round(float(normalized_mutual_info_score(yva, lab_val)), 4),
                         "seconds": round(time.time() - t0, 1)})
            print(f"  {method:7s} k={k:<3d} sil={sil:.3f} "
                  f"val ARI={rows[-1]['val_ari']:.3f} NMI={rows[-1]['val_nmi']:.3f}")
    C.save_rows(rows, out / "c_cluster_selection.csv")

    best = max(rows, key=lambda r: r["val_ari"])
    best_unsup = max(rows, key=lambda r: (r["silhouette_train"]
                                          if r["silhouette_train"] == r["silhouette_train"]
                                          else -9))
    print(f"  selected: {best['method']} k={best['k']} (validation ARI); "
          f"purely unsupervised pick would be {best_unsup['method']} k={best_unsup['k']}")

    # ---- final clustering: fit on training codes, assign test codes ------
    if best["method"] == "kmeans":
        final = KMeans(n_clusters=best["k"], n_init=10, random_state=args.seed).fit(zfit)
        lab_te = final.predict(zte_s)
        lab_tr = final.labels_
    elif best["method"] == "gmm":
        final = GaussianMixture(n_components=best["k"], covariance_type="diag",
                                random_state=args.seed, max_iter=200).fit(zfit)
        lab_te = final.predict(zte_s)
        lab_tr = final.predict(zfit)
    else:
        zsub, ysub, _ = subsample(zfit, yfit, min(10000, len(yfit)), seed=args.seed)
        final = AgglomerativeClustering(n_clusters=best["k"], linkage="ward").fit(zsub)
        lab_tr = final.labels_
        cents = np.stack([zsub[lab_tr == c].mean(0) for c in range(best["k"])])
        lab_te = pairwise_distances_argmin(zte_s, cents)

    test_ari = float(adjusted_rand_score(yte, lab_te))
    test_nmi = float(normalized_mutual_info_score(yte, lab_te))
    k = best["k"]
    cont = np.zeros((10, k), dtype=int)
    for t, c in zip(yte, lab_te):
        cont[t, c] += 1
    print(f"  TEST ARI={test_ari:.4f}  NMI={test_nmi:.4f}")
    C.plot_matrix(cont, out / "c_contingency.png", ylabels=config.CLASS_NAMES,
                  xlabels=[f"c{j}" for j in range(k)],
                  title=f"Test cluster-to-class contingency ({best['method']}, k={k}, "
                        f"ARI={test_ari:.3f})", xlabel="cluster", ylabel="true class")

    # cluster purity / majority mapping (labels used only for evaluation)
    majority = cont.argmax(0)
    cluster_acc = float(sum(cont[majority[c], c] for c in range(k)) / cont.sum())

    # ---- quantitative SVM vs clustering disagreement ---------------------
    cm = state["cm"]
    disagreements = []
    for i, j in combinations(range(10), 2):
        ni, nj = cm[i].sum(), cm[j].sum()
        svm_err = float(cm[i, j] + cm[j, i]) / float(ni + nj)
        # how much the two classes share clusters (overlap coefficient)
        mix = float(2 * np.minimum(cont[i], cont[j]).sum()) / float(ni + nj)
        disagreements.append({
            "class_a": config.CLASS_NAMES[i], "class_b": config.CLASS_NAMES[j],
            "svm_pairwise_test_error": round(svm_err, 4),
            "cluster_overlap": round(mix, 4),
            "gap_cluster_minus_svm": round(mix - svm_err, 4),
        })
    disagreements.sort(key=lambda d: -d["gap_cluster_minus_svm"])
    C.save_rows(disagreements, out / "c_svm_vs_cluster_pairs.csv")
    top = disagreements[:5]
    bottom = disagreements[-3:]
    for d in top[:3]:
        print(f"  disagreement: {d['class_a']}/{d['class_b']} "
              f"SVM err={d['svm_pairwise_test_error']:.3f} but cluster overlap="
              f"{d['cluster_overlap']:.3f}")

    plt = C._plt()
    fig, ax = plt.subplots(figsize=(6.2, 4.6), dpi=150)
    xs = [d["svm_pairwise_test_error"] for d in disagreements]
    ys = [d["cluster_overlap"] for d in disagreements]
    ax.scatter(xs, ys, s=22, alpha=0.7)
    for d in top[:4] + bottom[:2]:
        ax.annotate(f"{d['class_a'][:4]}/{d['class_b'][:4]}",
                    (d["svm_pairwise_test_error"], d["cluster_overlap"]),
                    fontsize=7, xytext=(3, 3), textcoords="offset points")
    lim = max(max(xs), max(ys)) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=0.8)
    ax.set_xlabel("SVM pairwise test error")
    ax.set_ylabel("cluster overlap of the pair (test)")
    ax.set_title("Q4(c) where supervised and unsupervised views disagree")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "c_svm_vs_cluster.png")
    plt.close(fig)
    print(f"[plot] {out/'c_svm_vs_cluster.png'}")

    svm_per_class = state and C.per_class_accuracy(torch.tensor(state["pred_te"]),
                                                   torch.tensor(state["yte"]))
    res = {
        "selection_rows": rows,
        "selected": best,
        "unsupervised_only_pick": best_unsup,
        "fit_n": int(n_fit),
        "test_ari": test_ari, "test_nmi": test_nmi,
        "test_cluster_accuracy_majority_mapping": round(cluster_acc, 4),
        "contingency": cont.tolist(),
        "class_names": config.CLASS_NAMES,
        "svm_test_acc": state["test_acc"],
        "svm_per_class_test_acc": svm_per_class,
        "largest_disagreements": top,
        "smallest_disagreements": bottom,
    }
    C.save_json(res, out / "c_results.json")
    return res


# ---------------------------------------------------------------------------


def main():
    ap = C.base_argparser("Q4 (bonus): SVM sweep, boundary analysis, clustering")
    ap.add_argument("--only", choices=["a", "b", "c"], default=None)
    ap.add_argument("--svm-max-iter", type=int, default=-1,
                    help="libsvm iteration cap; -1 = no cap. Use e.g. 2000000 if a "
                         "linear/high-C cell is taking too long on your machine.")
    args = ap.parse_args()
    bud = C.budget(args)
    out = C.qdir("q4")
    device = C.get_device(verbose=False)
    C.set_seed(args.seed)
    rep, rep_name = load_representation(args, device)
    data = C.Cifar(seed=args.seed)     # images, needed for the Q4(b) figures

    state, res_a = part_a(rep, device, bud, args, out)
    res = {"representation": rep_name, "a": {k: v for k, v in res_a.items()
                                             if k != "sweep_rows"}}
    if args.only in (None, "b", "c"):
        res["b"] = part_b(state, data, rep, out)
        res["c"] = part_c(state, rep, bud, args, out)
    C.save_json({"mode": args.mode, "seed": args.seed, "results": res},
                out / "q4_summary.json")
    C.banner("Q4 done -> results/q4/")


if __name__ == "__main__":
    main()
