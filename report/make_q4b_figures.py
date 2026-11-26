"""
Regenerate the Q4(b) figures (full and compact versions) without rerunning
the whole of q4.py.

The selected SVM (linear, C=1e-3) is refitted on the saved 20k subset
(results/shared/q4_svm_subsets.npz). libsvm is deterministic, so this
reproduces the model used in q4.py exactly. The script checks that against the
reported test accuracy before drawing anything.

    cd ml3 && python report/make_q4b_figures.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                     # noqa: E402
import torch                           # noqa: E402
from sklearn.svm import SVC            # noqa: E402

import common as C                     # noqa: E402
import config                          # noqa: E402
import q4                              # noqa: E402


def main():
    import os
    os.chdir(ROOT)
    out = C.qdir("q4")
    a = json.loads((out / "a_results.json").read_text())
    best = a["selected"]
    rep, _ = q4.load_representation(None, None)
    sub = np.load(C.SHARED() / "q4_svm_subsets.npz")
    final_idx = sub["final_idx"]

    zf, yf = rep["ztr"][final_idx], rep["ytr"][final_idx]
    zf, _, zte = q4.standardise(zf, rep["zva"], rep["zte"])
    kw = dict(next(k for k in q4.KERNELS if k[0] == best["kernel"])[1])
    model = SVC(C=best["C"], kernel=best["kernel"], cache_size=800,
                decision_function_shape="ovo", max_iter=2_000_000, **kw)
    model.fit(zf, yf)
    pred = model.predict(zte)
    acc = float((pred == rep["yte"]).mean())
    print(f"refitted {best['kernel']} C={best['C']}: test acc {acc:.4f} "
          f"(reported {a['final']['test_acc']:.4f})")
    assert abs(acc - a["final"]["test_acc"]) < 1e-9, "refit does not reproduce q4.py"

    state = {"model": model, "pred_te": pred,
             "cm": C.confusion(torch.tensor(pred), torch.tensor(rep["yte"])),
             "zf": zf, "yf": yf, "final_idx": final_idx, "zte": zte, "yte": rep["yte"]}
    data = C.Cifar(seed=config.SEED)
    q4.part_b(state, data, rep, out)


if __name__ == "__main__":
    main()
