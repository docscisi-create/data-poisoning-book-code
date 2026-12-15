"""Chapter 11: an end-to-end case study on Fashion-MNIST.
A supplier delivers training data in which 2% of images carry a small patch
and are relabelled "Sneaker".  The defender does not know the target class.
Pipeline: train -> scan every class with activation clustering -> remove the
suspicious cluster, widened with spectral scores -> retrain -> fine-tune on a
small trusted set.  Three seeds, all numbers measured."""
import copy

import numpy as np

from dpbook.ch09_detection import activation_clustering, spectral_scores
from dpbook.common import (FASHION_CLASSES, add_patch, backdoor_metrics, features, load_images, make_cnn, mpl,
                           poison_backdoor, save_json, savefig, set_seed, train_model)

TARGET, RATE, EPOCHS = 7, 0.02, 4
trig = lambda a: add_patch(a, size=4)


def run(seed, data):
    x, y, xt, yt = data
    set_seed(seed)
    rng = np.random.default_rng(seed)
    trusted = rng.choice(len(y), 1200, replace=False)            # 2% trusted, verified by hand
    r = {"seed": seed}
    m0 = train_model(make_cnn(), x, y, epochs=EPOCHS, seed=seed)
    r["clean_model"] = backdoor_metrics(m0, xt, yt, trig, TARGET)
    xp, yp, idx = poison_backdoor(x, y, RATE, TARGET, trig, seed=seed)
    is_p = np.zeros(len(yp), bool); is_p[idx] = True
    m1 = train_model(make_cnn(), xp, yp, epochs=EPOCHS, seed=seed)
    r["poisoned_model"] = backdoor_metrics(m1, xt, yt, trig, TARGET)
    F = features(m1, xp)
    shares, flags = {}, np.zeros(len(yp), bool)
    for c in range(10):
        ids = np.where(yp == c)[0]
        small, share = activation_clustering(F[ids], seed=seed)
        shares[FASHION_CLASSES[c]] = round(share, 4)
        if share < 0.35:
            sc = spectral_scores(F[ids])
            n_rm = int(1.5 * small.sum())                         # widen: 1.5 x the small cluster
            flags[ids[np.argsort(-sc)[:n_rm]]] = True
            flags[ids[small]] = True
    r["ac_shares"] = shares
    r["suspicious_classes"] = [k for k, v in shares.items() if v < 0.35]
    r["flagged"] = int(flags.sum())
    r["recall"] = float((flags & is_p).sum() / is_p.sum())
    r["precision"] = float((flags & is_p).sum() / max(1, flags.sum()))
    m2 = train_model(make_cnn(), xp[~flags], yp[~flags], epochs=EPOCHS, seed=seed)
    r["after_removal"] = backdoor_metrics(m2, xt, yt, trig, TARGET)
    m3 = train_model(copy.deepcopy(m2), x[trusted], y[trusted], epochs=3, lr=5e-4, seed=seed)
    r["after_removal_and_finetune"] = backdoor_metrics(m3, xt, yt, trig, TARGET)
    m4 = train_model(copy.deepcopy(m1), x[trusted], y[trusted], epochs=3, lr=5e-4, seed=seed)
    r["finetune_only"] = backdoor_metrics(m4, xt, yt, trig, TARGET)
    print(r, flush=True)
    return r


if __name__ == "__main__":
    plt = mpl()
    data = load_images("fashion")
    rows = [run(s, data) for s in [0, 1, 2]]
    stages = ["clean_model", "poisoned_model", "finetune_only", "after_removal", "after_removal_and_finetune"]
    summary = {s: {"clean_mean": round(float(np.mean([r[s][0] for r in rows])), 4),
                   "clean_std": round(float(np.std([r[s][0] for r in rows])), 4),
                   "asr_mean": round(float(np.mean([r[s][1] for r in rows])), 4),
                   "asr_std": round(float(np.std([r[s][1] for r in rows])), 4)} for s in stages}
    summary["detection"] = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in ["flagged", "recall", "precision"]}
    summary["n_poison"] = int(round(RATE * 60000))
    save_json({"summary": summary, "rows": rows, "target": FASHION_CLASSES[TARGET], "rate": RATE,
               "epochs": EPOCHS, "trusted_set": 1200}, "ch11_case_study.json")
    print(summary)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    labels = ["clean\nmodel", "poisoned\nmodel", "fine-tune\nonly", "detect +\nremove", "detect + remove\n+ fine-tune"]
    xs = np.arange(len(stages))
    ax.bar(xs - 0.2, [summary[s]["clean_mean"] for s in stages], 0.4, yerr=[summary[s]["clean_std"] for s in stages],
           capsize=3, label="clean test accuracy")
    ax.bar(xs + 0.2, [summary[s]["asr_mean"] for s in stages], 0.4, yerr=[summary[s]["asr_std"] for s in stages],
           capsize=3, label="attack success rate")
    ax.set_xticks(xs, labels, fontsize=8); ax.set_ylim(0, 1.05); ax.legend(fontsize=8)
    savefig(fig, "fig11_1_case_study")
    plt.close(fig)
