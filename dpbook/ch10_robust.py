"""Chapter 10: robust training and certified defences.
 (a) Deep Partition Aggregation (DPA) on MNIST with certified accuracy, and what
     happens when the poisoning budget is far above the certificate;
 (b) removing a backdoor after training: fine-tuning and fine-pruning;
 (c) trimmed-loss (TRIM-style) training against flipped labels."""
import hashlib

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from dpbook.ch03_label_flipping import flip_confident
from dpbook.common import (_torch, add_patch, backdoor_metrics, load_images, make_cnn, mpl, poison_backdoor,
                           predict, save_json, savefig, set_seed, to_tensor, train_model)

TARGET = 0


# ------------------------------------------------------------------ (a) DPA
def partition_of(img, k):
    """Each training image goes to the partition given by a hash of its bytes, so
    adding or removing one image changes exactly one partition."""
    return int(hashlib.sha256(img.tobytes()).hexdigest(), 16) % k


def dpa_train(x, y, k, seed=0):
    parts = np.array([partition_of(im, k) for im in x])
    models = []
    for p in range(k):
        ids = np.where(parts == p)[0]
        epochs = max(3, int(round(30000 / len(ids))))
        set_seed(seed + p)
        models.append(train_model(make_cnn(), x[ids], y[ids], epochs=epochs, seed=seed + p))
    return models


def dpa_predict(models, xt):
    votes = np.zeros((len(xt), 10), int)
    for m in models:
        votes[np.arange(len(xt)), predict(m, xt)] += 1
    pred = votes.argmax(1)                      # ties go to the smaller label (argmax)
    top = votes[np.arange(len(xt)), pred]
    runner = np.zeros(len(xt), int)
    for i in range(len(xt)):
        others = [votes[i, c] + (1 if c < pred[i] else 0) for c in range(10) if c != pred[i]]
        runner[i] = max(others)
    radius = np.maximum((top - runner) // 2, -1)  # certified number of poisoned samples tolerated
    return pred, radius


def dpa_experiment(plt):
    x, y, xt, yt = load_images("mnist")
    out = {}
    curves = {}
    for k in [25, 50, 100]:
        models = dpa_train(x, y, k)
        pred, rad = dpa_predict(models, xt)
        rs = np.arange(0, 51)
        cert = [float(((pred == yt) & (rad >= r)).mean()) for r in rs]
        curves[k] = cert
        out[f"k={k}"] = {"clean_acc": float((pred == yt).mean()), "median_radius_correct": float(np.median(rad[pred == yt])),
                         "cert_acc_r5": cert[5], "cert_acc_r10": cert[10], "cert_acc_r20": cert[20]}
        print(k, out[f"k={k}"], flush=True)
        if k == 50:
            trig = lambda a: add_patch(a)
            xp, yp, idx = poison_backdoor(x, y, 0.01, TARGET, trig, seed=0)
            pm = dpa_train(xp, yp, k)
            pp, _ = dpa_predict(pm, xt)
            pt, _ = dpa_predict(pm, trig(xt[yt != TARGET]))
            out["k=50|badnets_1pct"] = {"n_poison": int(len(idx)), "clean_acc": float((pp == yt).mean()),
                                        "asr": float((pt == TARGET).mean())}
            print(out["k=50|badnets_1pct"], flush=True)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for k, c in curves.items():
        ax.plot(range(len(c)), c, label=f"DPA, k = {k} partitions")
    ax.set_xlabel("number of inserted/removed training images (certified radius)")
    ax.set_ylabel("certified test accuracy"); ax.legend(fontsize=8)
    savefig(fig, "fig10_1_dpa_certified")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ (b) fine-tune / fine-prune
def channel_activity(model, x):
    torch = _torch()
    with torch.no_grad():
        h = model.conv(to_tensor(x))           # output of the last conv block: N x 32 x 4 x 4
    return h.mean((0, 2, 3)).numpy()


def prune_channels(model, chans):
    """Zero the weights of the chosen channels in the last conv layer."""
    torch = _torch()
    conv = model.conv[3]
    with torch.no_grad():
        conv.weight[chans] = 0
        conv.bias[chans] = 0
    mask = torch.ones(32)
    mask[chans] = 0

    def keep_pruned(grad):
        return grad * mask.view(-1, 1, 1, 1)
    conv.weight.register_hook(keep_pruned)
    conv.bias.register_hook(lambda g: g * mask)
    return model


def backdoor_removal():
    x, y, xt, yt = load_images("mnist")
    trig = lambda a: add_patch(a)
    rows = []
    for seed in [0, 1, 2]:
        set_seed(seed)
        rng = np.random.default_rng(seed)
        clean_ids = rng.choice(len(y), 600, replace=False)      # the defender's small trusted set (1%)
        xp, yp, _ = poison_backdoor(x, y, 0.01, TARGET, trig, seed=seed)
        m = train_model(make_cnn(), xp, yp, epochs=3, seed=seed)
        r = {"seed": seed}
        r["poisoned"] = backdoor_metrics(m, xt, yt, trig, TARGET)
        import copy
        ft = train_model(copy.deepcopy(m), x[clean_ids], y[clean_ids], epochs=5, lr=1e-3, seed=seed)
        r["fine_tune"] = backdoor_metrics(ft, xt, yt, trig, TARGET)
        act = channel_activity(m, x[clean_ids])
        order = np.argsort(act)                                 # least active on clean data first
        for frac in [0.25, 0.5, 0.75]:
            pm = prune_channels(copy.deepcopy(m), order[:int(frac * 32)])
            r[f"prune_{frac}"] = backdoor_metrics(pm, xt, yt, trig, TARGET)
            pm = train_model(pm, x[clean_ids], y[clean_ids], epochs=5, lr=1e-3, seed=seed)
            r[f"fine_prune_{frac}"] = backdoor_metrics(pm, xt, yt, trig, TARGET)
        rows.append(r)
        print(r, flush=True)
    keys = [k for k in rows[0] if k != "seed"]
    return {k: {"clean_acc": round(float(np.mean([r[k][0] for r in rows])), 4),
                "asr": round(float(np.mean([r[k][1] for r in rows])), 4)} for k in keys}


# ------------------------------------------------------------------ (c) trimmed-loss training
def trimmed_training(eps_list=(0.1, 0.2, 0.3), iters=10):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    d = load_digits()
    res = {}
    for seed in [0, 1, 2, 3, 4]:
        xtr, xte, ytr, yte = train_test_split(d.data, d.target, test_size=0.3, stratify=d.target, random_state=seed)
        yp, _ = flip_confident(xtr, ytr, 0.2, 10, np.random.default_rng(seed))
        mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        res.setdefault("plain", []).append(mk().fit(xtr, yp).score(xte, yte))
        res.setdefault("clean", []).append(mk().fit(xtr, ytr).score(xte, yte))
        for eps in eps_list:
            keep = np.ones(len(yp), bool)
            for _ in range(iters):
                m = mk().fit(xtr[keep], yp[keep])
                p = m.predict_proba(xtr)
                loss = -np.log(p[np.arange(len(yp)), yp] + 1e-12)
                keep = np.zeros(len(yp), bool)
                keep[np.argsort(loss)[:int((1 - eps) * len(yp))]] = True
            flipped = yp != ytr
            res.setdefault(f"trim_{eps}", []).append(m.score(xte, yte))
            res.setdefault(f"trim_{eps}_removed_flipped", []).append(float((~keep[flipped]).mean()))
    out = {k: round(float(np.mean(v)), 4) for k, v in res.items()}
    print(out)
    return out


if __name__ == "__main__":
    plt = mpl()
    out = {"trimmed_loss_digits_confident20": trimmed_training()}
    out["backdoor_removal_mnist_badnets1pct"] = backdoor_removal()
    out["dpa_mnist"] = dpa_experiment(plt)
    save_json(out, "ch10_robust.json")
