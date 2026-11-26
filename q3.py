"""
Q3 -- Convolutional autoencoders: bottleneck size, denoising, and how much
      class information the learned code actually carries.

(a) Three convolutional autoencoders that differ *only* in the width of the
    bottleneck (16 / 64 / 256 units).  Identical trunk, identical optimiser,
    identical number of epochs.  Selection on validation reconstruction error.

(b) Corruption = random masking: one 16x16 square (25% of the pixels) per
    image, at a uniformly random position, set to black.  The pixels under the
    mask are gone, but CIFAR-10 images are spatially redundant, so the missing
    region can plausibly be inferred from its surroundings -- a case where
    reconstruction could reasonably help.  A denoising (inpainting) autoencoder
    is trained with masked inputs (a fresh random mask every batch) and clean
    targets; no labels are used anywhere in its training.  The *fixed* CNN
    classifier introduced in Q1(a) then scores: clean images, masked images,
    the clean autoencoder's reconstructions of masked images (baseline), and
    the denoising autoencoder's reconstructions.  Validation and test masks
    are drawn once with fixed seeds, so every model sees identical inputs.

(c) The encoders are frozen and a linear probe is fitted on their codes.  The
    probe accuracy is compared with the reconstruction error of the very same
    models to see whether "reconstructs better" implies "knows more about the
    class".  Two reference rows are added: raw pixels (no learning) and the
    penultimate features of the supervised CNN from Q1(a).  The candidate with
    the highest *validation* probe accuracy is exported as the fixed
    representation for Q4.

Outputs: results/q3/   (and results/shared/features_*.npz, reused by Q4)
"""

from __future__ import annotations

import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C
import config
import shared_models as SM


# ---------------------------------------------------------------------------
#  Autoencoder training / evaluation (images live in [0,1])
# ---------------------------------------------------------------------------


def corrupt_batch(x, mask_size):
    """Fresh random square mask per image, used during denoising training."""
    return C.random_square_mask(x, mask_size)


@torch.no_grad()
def ae_reconstruction_error(model, x_uint8, device, fixed_corrupt=None, batch_size=512):
    """Mean per-pixel MSE against the clean image, plus PSNR."""
    model.eval()
    se, n = 0.0, 0
    for k in range(0, len(x_uint8), batch_size):
        clean = (x_uint8[k:k + batch_size].float() / 255.0).to(device)
        if fixed_corrupt is not None:
            inp = fixed_corrupt[k:k + batch_size].to(device)
        else:
            inp = clean
        rec, _ = model(inp)
        se += F.mse_loss(rec, clean, reduction="sum").item()
        n += clean.numel()
    mse = se / n
    return mse, float(10 * np.log10(1.0 / max(mse, 1e-12)))


@torch.no_grad()
def ae_reconstruct(model, x_uint8, device, fixed_corrupt=None, batch_size=512):
    model.eval()
    outs = []
    for k in range(0, len(x_uint8), batch_size):
        if fixed_corrupt is not None:
            inp = fixed_corrupt[k:k + batch_size].to(device)
        else:
            inp = (x_uint8[k:k + batch_size].float() / 255.0).to(device)
        rec, _ = model(inp)
        outs.append(rec.float().cpu())
    return torch.cat(outs)


@torch.no_grad()
def ae_encode(model, x_uint8, device, batch_size=512):
    model.eval()
    zs = []
    for k in range(0, len(x_uint8), batch_size):
        x = (x_uint8[k:k + batch_size].float() / 255.0).to(device)
        zs.append(model.encode(x).float().cpu())
    return torch.cat(zs)


def train_autoencoder(model, data, device, *, epochs, lr, batch_size, mask_size=None,
                      tag="ae", seed=config.SEED, log_every=2):
    """
    mask_size=None -> plain autoencoder (input = target = augmented clean image)
    mask_size=k    -> denoising autoencoder (input = masked, target = clean)
    Labels are never touched.
    """
    val_inp = (C.masked_split(data.xva, mask_size, config.CORRUPT_SEED + 1)
               if mask_size else None)
    model = model.to(device)
    pipe = C.Pipeline(data.mean, data.std, augment=True, normalize=False)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    autocast, scaler = C.amp_tools(device)
    hist = []
    for ep in range(epochs):
        model.train()
        run, seen = 0.0, 0
        drop_last = (len(data.ytr) % batch_size) == 1
        for xb, _, _ in C.batches(data.xtr, data.ytr, batch_size, shuffle=True,
                                  seed=seed * 977 + ep, drop_last=drop_last):
            target = pipe(xb.to(device, non_blocking=True))        # augmented, [0,1]
            inp = corrupt_batch(target, mask_size) if mask_size else target
            opt.zero_grad(set_to_none=True)
            with autocast():
                rec, _ = model(inp)
                loss = F.mse_loss(rec, target)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run += loss.item() * len(xb)
            seen += len(xb)
        sched.step()
        val_mse, val_psnr = ae_reconstruction_error(
            model, data.xva, device, fixed_corrupt=val_inp)
        hist.append({"epoch": ep + 1, "train_mse": run / seen,
                     "val_mse": val_mse, "val_psnr": val_psnr})
        if (ep + 1) % log_every == 0 or ep == epochs - 1:
            print(f"  [{tag}] ep {ep+1:3d}/{epochs} train_mse={run/seen:.5f} "
                  f"val_mse={val_mse:.5f} ({val_psnr:.2f} dB)")
    return model, hist


# ---------------------------------------------------------------------------
#  Part (a)
# ---------------------------------------------------------------------------


def part_a(data, device, bud, args, out):
    C.banner("Q3(a)  three bottleneck sizes")
    rows, hists, models = [], {}, {}
    for latent in config.AE_LATENTS:
        name = f"ae_latent{latent}"
        model = C.ConvAE(latent=latent)
        meta_cached = None if args.force else C.load_ckpt(model, name, device)
        if meta_cached is None:
            C.set_seed(args.seed)
            model = C.ConvAE(latent=latent)
            model, hist = train_autoencoder(model, data, device, epochs=bud["epochs_ae"],
                                            lr=config.AE_LR, batch_size=bud["batch_size"],
                                            tag=name, seed=args.seed)
            C.save_rows(hist, C.SHARED() / f"history_{name}.csv")
            val_mse, val_psnr = ae_reconstruction_error(model, data.xva, device)
            C.save_ckpt(model, name, {"latent": latent, "params": C.count_params(model),
                                      "val_mse": val_mse, "val_psnr": val_psnr})
        else:
            model = model.to(device)
            hist = []
            val_mse, val_psnr = ae_reconstruction_error(model, data.xva, device)
        models[latent] = model
        hists[f"latent {latent}"] = [{"epoch": h["epoch"], "train_acc": h["train_mse"],
                                      "val_acc": h["val_mse"]} for h in hist]
        compression = (3 * 32 * 32) / latent
        rows.append({"model": name, "bottleneck": latent,
                     "compression_vs_3072_pixels": round(compression, 1),
                     "params": C.count_params(model),
                     "val_mse": round(val_mse, 6), "val_psnr_db": round(val_psnr, 3)})
        print(f"  {name}: params={C.fmt_params(C.count_params(model))} "
              f"val_mse={val_mse:.5f} ({val_psnr:.2f} dB)")

    best = min(rows, key=lambda r: r["val_mse"])
    sel_latent = best["bottleneck"]
    te_mse, te_psnr = ae_reconstruction_error(models[sel_latent], data.xte, device)
    best["test_mse"] = round(te_mse, 6)
    best["test_psnr_db"] = round(te_psnr, 3)
    C.save_rows(rows, out / "a_autoencoder_table.csv")
    if any(hists.values()):
        C.plot_histories({k: v for k, v in hists.items() if v}, path=out / "a_ae_curves.png",
                         title="Q3(a) reconstruction MSE, train (solid) / val (dashed)",
                         ylabel="per-pixel MSE")

    # qualitative reconstructions
    idx = torch.arange(0, len(data.yte), max(1, len(data.yte) // 8))[:8]
    panels, titles = [], []
    for i in idx:
        panels.append(data.xte[i].float() / 255.0)
        titles.append(f"orig ({config.CLASS_NAMES[data.yte[i]]})")
    for latent in config.AE_LATENTS:
        rec = ae_reconstruct(models[latent], data.xte[idx], device)
        for j in range(len(idx)):
            panels.append(rec[j])
            titles.append(f"latent {latent}")
    C.plot_image_grid(panels, titles, out / "a_reconstructions.png", ncol=len(idx),
                      suptitle="Q3(a) originals and reconstructions by bottleneck size")

    res = {"rows": rows, "selected_latent": sel_latent,
           "selection_rule": "lowest validation reconstruction MSE",
           "selected_test_mse": te_mse, "selected_test_psnr_db": te_psnr,
           "note": ("Reconstruction error alone always prefers the widest bottleneck; "
                    "part (c) checks whether that is also the best code for classification.")}
    C.save_json(res, out / "a_results.json")
    return models, res


# ---------------------------------------------------------------------------
#  Part (b)
# ---------------------------------------------------------------------------


def part_b(data, device, bud, args, out, clean_models, sel_latent):
    C.banner("Q3(b)  denoising autoencoder and the fixed classifier")
    msize = config.MASK_SIZE

    # ---- fixed classifier: the clean CNN introduced in Q1(a) ------------
    _, cnn_fac, pair_info = SM.build_matched_pair()
    clf, _, clf_meta = SM.get_or_train("cnn_matched_clean", cnn_fac, data, device,
                                       bud, args, lr_key="cnn_family")
    clf.eval()

    # ---- the denoising autoencoder ---------------------------------------
    name = f"dae_latent{sel_latent}_mask{msize}"
    dae = C.ConvAE(latent=sel_latent)
    if args.force or C.load_ckpt(dae, name, device) is None:
        C.set_seed(args.seed)
        dae = C.ConvAE(latent=sel_latent)
        dae, dhist = train_autoencoder(dae, data, device, epochs=bud["epochs_ae"],
                                       lr=config.AE_LR, batch_size=bud["batch_size"],
                                       mask_size=msize, tag=name, seed=args.seed)
        C.save_rows(dhist, C.SHARED() / f"history_{name}.csv")
        C.save_ckpt(dae, name, {"latent": sel_latent, "mask_size": msize,
                                "params": C.count_params(dae)})
    dae = dae.to(device)

    # ---- the fixed masked test set ------------------------------
    xte_corrupt = C.masked_split(data.xte, msize, config.CORRUPT_SEED)

    ae_clean = clean_models[sel_latent]
    variants = {
        "clean images": (data.xte.float() / 255.0),
        "masked images (%dx%d)" % (msize, msize): xte_corrupt,
        "clean-AE reconstruction of masked": ae_reconstruct(ae_clean, data.xte, device,
                                                               fixed_corrupt=xte_corrupt),
        "denoising-AE reconstruction of masked": ae_reconstruct(dae, data.xte, device,
                                                                   fixed_corrupt=xte_corrupt),
        "clean-AE reconstruction of clean": ae_reconstruct(ae_clean, data.xte, device),
        "denoising-AE reconstruction of clean": ae_reconstruct(dae, data.xte, device),
    }
    # Hole-only composites: keep every observed pixel and take the reconstruction
    # only where the input is black in all three channels (the mask).  This
    # separates "useful content filled into the hole" from "blur everywhere else".
    hole = (xte_corrupt == 0).all(dim=1, keepdim=True)
    for who in ("clean-AE", "denoising-AE"):
        rec = variants[f"{who} reconstruction of masked"]
        variants[f"{who} fill of hole only (observed pixels kept)"] = torch.where(
            hole, rec, xte_corrupt)

    mean = torch.tensor(data.mean).view(1, 3, 1, 1)
    std = torch.tensor(data.std).view(1, 3, 1, 1)
    rows = []
    clean_ref = data.xte.float() / 255.0
    with torch.no_grad():
        for vname, imgs in variants.items():
            logits = []
            for k in range(0, len(imgs), 512):
                xb = ((imgs[k:k + 512] - mean) / std).to(device)
                logits.append(clf(xb).float().cpu())
            logits = torch.cat(logits)
            st = C.softmax_stats(logits, data.yte)
            mse = F.mse_loss(imgs, clean_ref).item()
            rows.append({"input to the fixed CNN": vname,
                         "mse_vs_clean": round(mse, 6),
                         "psnr_db": round(float(10 * np.log10(1 / max(mse, 1e-12))), 2),
                         **{k: round(v, 4) for k, v in st.items()}})
            print(f"  {vname:48s} acc={st['accuracy']:.4f} conf={st['mean_confidence']:.3f} "
                  f"mse={mse:.5f}")
    C.save_rows(rows, out / "b_denoising_table.csv")

    acc = {r["input to the fixed CNN"]: r["accuracy"] for r in rows}
    a_clean = acc["clean images"]
    a_corr = acc["masked images (%dx%d)" % (msize, msize)]
    a_dae = acc["denoising-AE reconstruction of masked"]
    a_ae = acc["clean-AE reconstruction of masked"]
    recovery = (a_dae - a_corr) / (a_clean - a_corr) if abs(a_clean - a_corr) > 1e-9 else None
    res = {
        "corruption": {"type": "random square mask (set to black)", "mask_size": msize,
                       "fraction_of_pixels": round(msize * msize / 1024, 4),
                       "applied_to": "fixed masks for validation and test (seeded), "
                                     "a fresh random mask every batch during training",
                       "why": "the masked pixels are lost but natural images are "
                              "spatially redundant, so the hole can plausibly be "
                              "inferred from its surroundings"},
        "denoising_protocol": {"input": "masked training image", "target": "clean training image",
                               "labels_used": False, "epochs": bud["epochs_ae"],
                               "optimiser": "Adam", "lr": config.AE_LR,
                               "architecture": "identical to the selected clean AE"},
        "classifier": {"name": "cnn_matched_clean (introduced in Q1(a))",
                       "params": clf_meta.get("params"), "frozen": True},
        "accuracy": acc,
        "accuracy_recovered_fraction": None if recovery is None else round(recovery, 4),
        "dae_hole_fill_recovered_fraction": (
            None if recovery is None else round(
                (acc["denoising-AE fill of hole only (observed pixels kept)"] - a_corr)
                / (a_clean - a_corr), 4)),
        "clean_ae_hole_fill_recovered_fraction": (
            None if recovery is None else round(
                (acc["clean-AE fill of hole only (observed pixels kept)"] - a_corr)
                / (a_clean - a_corr), 4)),
        "clean_ae_baseline_recovered_fraction": (
            None if recovery is None else round((a_ae - a_corr) / (a_clean - a_corr), 4)),
        "autoencoder_cost_on_clean_images": round(
            a_clean - acc["denoising-AE reconstruction of clean"], 4),
        "rows": rows,
    }
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2, default=str))
    C.save_json(res, out / "b_results.json")

    # qualitative: clean / masked / clean-AE / DAE
    idx = torch.arange(0, len(data.yte), max(1, len(data.yte) // 8))[:8]
    panels, titles = [], []
    for row_name, imgs in [("clean", variants["clean images"]),
                           ("masked", variants["masked images (%dx%d)" % (msize, msize)]),
                           ("clean-AE", variants["clean-AE reconstruction of masked"]),
                           ("denoising-AE", variants["denoising-AE reconstruction of masked"]),
                           ("DAE hole fill", variants["denoising-AE fill of hole only "
                                                      "(observed pixels kept)"])]:
        for i in idx:
            panels.append(imgs[i])
            titles.append(f"{row_name}\n{config.CLASS_NAMES[data.yte[i]]}")
    C.plot_image_grid(panels, titles, out / "b_denoising_examples.png", ncol=len(idx),
                      suptitle="Q3(b) masking and reconstructions")
    return dae, res, clf


# ---------------------------------------------------------------------------
#  Part (c)
# ---------------------------------------------------------------------------


def linear_probe(ztr, ytr, zva, yva, zte, yte, device, epochs=40, lr=1e-3,
                 batch_size=512, tag="probe", seed=config.SEED):
    """Logistic regression on frozen features (encoder parameters never move)."""
    mu, sd = ztr.mean(0, keepdim=True), ztr.std(0, keepdim=True) + 1e-6
    ztr, zva, zte = (ztr - mu) / sd, (zva - mu) / sd, (zte - mu) / sd
    torch.manual_seed(seed)
    head = nn.Linear(ztr.shape[1], 10).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    best_val, best_state = -1.0, None
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(ytr))
        for k in range(0, len(ytr), batch_size):
            sel = perm[k:k + batch_size]
            xb, yb = ztr[sel].to(device), ytr[sel].to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
        head.eval()
        with torch.no_grad():
            va = (head(zva.to(device)).argmax(1).cpu() == yva).float().mean().item()
        if va > best_val:
            best_val = va
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        logits = head(zte.to(device)).cpu()
    te = (logits.argmax(1) == yte).float().mean().item()
    print(f"  [{tag}] val={best_val:.4f} test={te:.4f}")
    return {"val_acc": best_val, "test_acc": te}, logits


@torch.no_grad()
def cnn_encode(clf, x_uint8, data, device, batch_size=512):
    """Penultimate features of the frozen supervised CNN (input normalised as in training)."""
    clf.eval()
    mean = torch.tensor(data.mean).view(1, 3, 1, 1).to(device)
    std = torch.tensor(data.std).view(1, 3, 1, 1).to(device)
    zs = []
    for k in range(0, len(x_uint8), batch_size):
        x = (x_uint8[k:k + batch_size].float() / 255.0).to(device)
        zs.append(clf.embed((x - mean) / std).float().cpu())
    return torch.cat(zs)


def part_c(data, device, bud, args, out, clean_models, dae, sel_latent, clf):
    C.banner("Q3(c)  how much class information is in the frozen codes?")
    encoders = {f"AE latent {l}": m for l, m in clean_models.items()}
    encoders[f"DAE latent {sel_latent}"] = dae
    # a raw-pixel probe gives the reference point for "no representation learning"
    rows = []
    feats_cache = {}
    for name, model in encoders.items():
        ztr = ae_encode(model, data.xtr, device)
        zva = ae_encode(model, data.xva, device)
        zte = ae_encode(model, data.xte, device)
        feats_cache[name] = (ztr, zva, zte)
        r, _ = linear_probe(ztr, data.ytr, zva, data.yva, zte, data.yte, device,
                            epochs=bud["epochs_probe"], lr=config.PROBE_LR, tag=name,
                            seed=args.seed)
        is_dae = name.startswith("DAE")
        mse_clean, psnr_clean = ae_reconstruction_error(model, data.xte, device)
        rows.append({"representation": name, "dim": ztr.shape[1],
                     "test_recon_mse_clean_input": round(mse_clean, 6),
                     "test_psnr_db": round(psnr_clean, 3),
                     "probe_val_acc": round(r["val_acc"], 4),
                     "probe_test_acc": round(r["test_acc"], 4),
                     "trained_on": "masked->clean" if is_dae else "clean->clean"})

    # supervised reference: penultimate features of the Q1(a) CNN
    name = "CNN penultimate (supervised, Q1a)"
    ztr, zva, zte = (cnn_encode(clf, x, data, device) for x in (data.xtr, data.xva, data.xte))
    feats_cache[name] = (ztr, zva, zte)
    r, _ = linear_probe(ztr, data.ytr, zva, data.yva, zte, data.yte, device,
                        epochs=bud["epochs_probe"], lr=config.PROBE_LR, tag=name,
                        seed=args.seed)
    rows.append({"representation": name, "dim": ztr.shape[1],
                 "test_recon_mse_clean_input": None, "test_psnr_db": None,
                 "probe_val_acc": round(r["val_acc"], 4),
                 "probe_test_acc": round(r["test_acc"], 4),
                 "trained_on": "clean images + labels (supervised)"})

    # raw pixel baseline
    flat = lambda x: (x.float() / 255.0).flatten(1)
    r, _ = linear_probe(flat(data.xtr), data.ytr, flat(data.xva), data.yva,
                        flat(data.xte), data.yte, device, epochs=bud["epochs_probe"],
                        lr=config.PROBE_LR, tag="raw pixels", seed=args.seed)
    rows.append({"representation": "raw pixels (3072-d)", "dim": 3072,
                 "test_recon_mse_clean_input": 0.0, "test_psnr_db": float("inf"),
                 "probe_val_acc": round(r["val_acc"], 4),
                 "probe_test_acc": round(r["test_acc"], 4), "trained_on": "-"})
    C.save_rows(rows, out / "c_probe_table.csv")

    ae_rows = [r for r in rows if r["representation"].startswith("AE")]
    mses = np.array([r["test_recon_mse_clean_input"] for r in ae_rows])
    accs = np.array([r["probe_test_acc"] for r in ae_rows])
    rho = None
    if len(ae_rows) > 2:
        from scipy.stats import spearmanr
        sr = spearmanr(-mses, accs)
        rho = float(getattr(sr, "statistic", sr[0]))

    plt = C._plt()
    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=150)
    for r in rows:
        if r["test_recon_mse_clean_input"] in (None, 0.0):
            continue
        ax.scatter(r["test_recon_mse_clean_input"], r["probe_test_acc"], s=60)
        ax.annotate(r["representation"], (r["test_recon_mse_clean_input"], r["probe_test_acc"]),
                    fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("test reconstruction MSE on clean input (lower = better)")
    ax.set_ylabel("linear probe test accuracy")
    ax.set_title("Q3(c) reconstruction quality vs. class information")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "c_recon_vs_probe.png")
    plt.close(fig)
    print(f"[plot] {out/'c_recon_vs_probe.png'}")

    # export the representation that Q4 will use (kept fixed from here on)
    best_probe = max([r for r in rows if not r["representation"].startswith("raw")],
                     key=lambda r: r["probe_val_acc"])
    chosen = best_probe["representation"]
    ztr, zva, zte = feats_cache[chosen]
    np.savez_compressed(C.SHARED() / "features_q4.npz",
                        ztr=ztr.numpy(), ytr=data.ytr.numpy(),
                        zva=zva.numpy(), yva=data.yva.numpy(),
                        zte=zte.numpy(), yte=data.yte.numpy(),
                        name=np.array(chosen))
    print(f"[saved] {C.SHARED()/'features_q4.npz'}  (representation = {chosen})")

    res = {"rows": rows,
           "spearman_rho_between_minus_mse_and_probe_acc_over_AEs": rho,
           "representation_exported_for_q4": chosen,
           "selected_by": ("highest linear-probe validation accuracy among the learned "
                           "representations (AE codes, DAE code, supervised CNN features)")}
    C.save_json(res, out / "c_results.json")
    return res


# ---------------------------------------------------------------------------


def main():
    ap = C.base_argparser("Q3: autoencoders, denoising, representations")
    args = ap.parse_args()
    bud = C.budget(args)
    out = C.qdir("q3")
    device = C.get_device()
    C.set_seed(args.seed)
    data = C.Cifar(seed=args.seed)

    models, res_a = part_a(data, device, bud, args, out)
    dae, res_b, clf = part_b(data, device, bud, args, out, models, res_a["selected_latent"])
    res_c = part_c(data, device, bud, args, out, models, dae, res_a["selected_latent"], clf)
    C.save_json({"mode": args.mode, "seed": args.seed,
                 "results": {"a": res_a, "b": {k: v for k, v in res_b.items() if k != "rows"},
                             "c": res_c}}, out / "q3_summary.json")
    C.banner("Q3 done -> results/q3/")


if __name__ == "__main__":
    main()
