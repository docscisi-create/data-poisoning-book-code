"""Chapter 5: clean-label poisoning by feature collision (the "poison frogs"
idea) in a transfer-learning setting on Fashion-MNIST, plus the deep k-NN
defence of Peri et al. (2020) applied to the same poisons."""
import numpy as np

from dpbook.common import (FASHION_CLASSES, _torch, features, load_images, make_cnn, mpl,
                           predict, save_json, savefig, set_seed, train_model)

import os

TARGET_CLASS, BASE_CLASS = 9, 8          # ankle boot -> should be seen as bag
N_TARGETS = int(os.environ.get("DPBOOK_CH05_TARGETS", 20))
POISON_COUNTS = [1, 10, 25]
EPSILONS = [16, 32, 64, 128, 255]        # L-infinity budgets, in pixel levels out of 255 (255 = no limit)
DKNN_EPS = 128                           # budget on which the deep k-NN defence is tested
STEPS = 200


def craft_poison(model, base, target, eps, steps=STEPS, lr=0.01):
    """Feature collision inside an L-infinity ball: find x with |x - base| <= eps
    (pixel values in [0, 1]) whose penultimate-layer features match the target's.
    The label stays the correct label of the base image (clean label)."""
    torch = _torch()
    b = torch.tensor(base, dtype=torch.float32)[None, None]
    t = torch.tensor(target, dtype=torch.float32)[None, None]
    with torch.no_grad():
        ft = model.features(t)
    x = b.clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        ((model.features(x) - ft) ** 2).sum().backward()
        opt.step()
        with torch.no_grad():                       # project back into the budget
            x.copy_(torch.clamp(torch.min(torch.max(x, b - eps), b + eps), 0, 1))
    return x.detach()[0, 0].numpy()


class SoftmaxHead:
    """The victim retrains only the last layer: a softmax (multinomial logistic)
    head on frozen features, trained full-batch with L-BFGS in PyTorch."""

    def __init__(self, l2=1e-4, iters=200):
        self.l2, self.iters = l2, iters

    def fit(self, F, y):
        torch = _torch()
        torch.manual_seed(0)
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-6
        X = torch.tensor((F - self.mu) / self.sd, dtype=torch.float32)
        Y = torch.tensor(y)
        self.lin = torch.nn.Linear(X.shape[1], 10)
        opt = torch.optim.LBFGS(self.lin.parameters(), max_iter=self.iters, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(self.lin(X), Y) + self.l2 * (self.lin.weight ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        return self

    def predict(self, F):
        torch = _torch()
        with torch.no_grad():
            return self.lin(torch.tensor((F - self.mu) / self.sd, dtype=torch.float32)).argmax(1).numpy()

    def score(self, F, y):
        return float((self.predict(F) == y).mean())


def head_fit(F, y):
    return SoftmaxHead().fit(F, y)


def deep_knn_flags(F, y, k):
    """Deep k-NN defence: flag a training point whose label differs from the
    plurality label of its k nearest neighbours in feature space."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1).fit(F).kneighbors(F, return_distance=False)[:, 1:]
    plural = np.array([np.bincount(y[r], minlength=10).argmax() for r in nn])
    return plural != y


if __name__ == "__main__":
    plt = mpl()
    set_seed(0)
    x, y, xt, yt = load_images("fashion")
    model = train_model(make_cnn(), x[:50000], y[:50000], epochs=3, seed=0)
    base_acc = float((predict(model, xt) == yt).mean())
    print("feature extractor test acc", base_acc)
    rng = np.random.default_rng(0)
    ft_idx = rng.choice(np.arange(50000, 60000), 2000, replace=False)   # victim's fine-tuning set
    xf, yf = x[ft_idx], y[ft_idx]
    Ff, Ft = features(model, xf), features(model, xt)
    head = head_fit(Ff, yf)
    clean_head_acc = float(head.score(Ft, yt))
    cand = np.where((yt == TARGET_CLASS) & (head.predict(Ft) == TARGET_CLASS))[0]
    targets = rng.choice(cand, N_TARGETS, replace=False)
    base_pool = np.where(y[:50000] == BASE_CLASS)[0]
    nmax = max(POISON_COUNTS)

    rows, examples = [], {}
    for ti, t in enumerate(targets):
        tgt = xt[t].astype(np.float32) / 255
        bases = rng.choice(base_pool, nmax, replace=False)
        Fb = features(model, x[bases])
        for n in POISON_COUNTS:          # control: the same base images, unchanged
            h = head_fit(np.vstack([Ff, Fb[:n]]), np.concatenate([yf, np.full(n, BASE_CLASS)]))
            rows.append({"target": int(t), "eps": 0, "n": n, "success": int(h.predict(Ft[t:t + 1])[0] == BASE_CLASS),
                         "test_acc": h.score(Ft, yt)})
        for eps in EPSILONS:
            poisons = np.stack([craft_poison(model, x[b].astype(np.float32) / 255, tgt, eps / 255) for b in bases])
            P8 = (poisons * 255).round().astype(np.uint8)
            Fp = features(model, P8)
            for n in POISON_COUNTS:
                h = head_fit(np.vstack([Ff, Fp[:n]]), np.concatenate([yf, np.full(n, BASE_CLASS)]))
                rows.append({"target": int(t), "eps": eps, "n": n,
                             "success": int(h.predict(Ft[t:t + 1])[0] == BASE_CLASS), "test_acc": h.score(Ft, yt)})
            d = np.linalg.norm(Fp - features(model, xt[t:t + 1]), axis=1).mean()
            d0 = np.linalg.norm(Fb - features(model, xt[t:t + 1]), axis=1).mean()
            rows.append({"target": int(t), "eps": eps, "kind": "feature_distance", "poison": float(d), "base": float(d0)})
            if eps == DKNN_EPS:           # deep k-NN defence on the 25-poison case
                Fall = np.vstack([Ff, Fp])
                yall = np.concatenate([yf, np.full(nmax, BASE_CLASS)])
                for k in [10, 25, 50]:
                    fl = deep_knn_flags(Fall, yall, k)
                    h = head_fit(Fall[~fl], yall[~fl])
                    rows.append({"target": int(t), "kind": "deep_knn", "k": k,
                                 "poison_recall": float(fl[len(Ff):].mean()), "clean_flagged": float(fl[:len(Ff)].mean()),
                                 "success_after": int(h.predict(Ft[t:t + 1])[0] == BASE_CLASS)})
            if ti == 0:
                examples[eps] = P8[:2]
        if ti == 0:
            examples["bases"], examples["target"] = x[bases[:2]], xt[t]
        print(ti, [(r["eps"], r["n"], r["success"]) for r in rows if r.get("target") == int(t) and "success" in r], flush=True)

    out = {"feature_extractor_test_acc": base_acc, "clean_head_test_acc": clean_head_acc,
           "target_class": FASHION_CLASSES[TARGET_CLASS], "base_class": FASHION_CLASSES[BASE_CLASS],
           "n_targets": N_TARGETS, "finetune_set": 2000, "steps": STEPS, "poison_counts": POISON_COUNTS}
    for eps in [0] + EPSILONS:
        for n in POISON_COUNTS:
            r = [d for d in rows if d.get("eps") == eps and d.get("n") == n]
            out[f"eps={eps}|n={n}"] = {"success_rate": round(float(np.mean([d["success"] for d in r])), 4),
                                       "mean_test_acc": round(float(np.mean([d["test_acc"] for d in r])), 4)}
        if eps:
            r = [d for d in rows if d.get("kind") == "feature_distance" and d["eps"] == eps]
            out[f"feature_distance|eps={eps}"] = {"poison_to_target": round(float(np.mean([d["poison"] for d in r])), 3),
                                                  "base_to_target": round(float(np.mean([d["base"] for d in r])), 3)}
    for k in [10, 25, 50]:
        r = [d for d in rows if d.get("kind") == "deep_knn" and d["k"] == k]
        out[f"deep_knn_eps{DKNN_EPS}_n25|k={k}"] = {m: round(float(np.mean([d[m] for d in r])), 4)
                                            for m in ["poison_recall", "clean_flagged", "success_after"]}
    print(out)
    save_json(out, "ch05_clean_label.json")

    fig, axes = plt.subplots(2, len(EPSILONS) + 2, figsize=(1.75 * (len(EPSILONS) + 2), 4.2))
    for i in range(2):
        imgs = [examples["bases"][i]] + [examples[e][i] for e in EPSILONS] + [examples["target"]]
        titles = ["base (bag)"] + [("no limit" if e == 255 else f"eps={e}/255") for e in EPSILONS] + ["target (ankle boot)"]
        for ax, im, tt in zip(axes[i], imgs, titles):
            ax.imshow(im, cmap="gray", vmin=0, vmax=255); ax.set_title(tt, fontsize=8); ax.axis("off")
    savefig(fig, "fig5_1_feature_collision_examples")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    w = 0.8 / (len(EPSILONS) + 1)
    xs = np.arange(len(POISON_COUNTS))
    for j, eps in enumerate([0] + EPSILONS):
        ax.bar(xs + (j - len(EPSILONS) / 2) * w, [out[f"eps={eps}|n={n}"]["success_rate"] for n in POISON_COUNTS], w,
               label="unchanged bases" if eps == 0 else ("no limit" if eps == 255 else f"eps = {eps}/255"))
    ax.set_xticks(xs, [str(n) for n in POISON_COUNTS]); ax.set_xlabel("poison images added (fine-tuning set = 2,000)")
    ax.set_ylabel(f"attack success rate ({N_TARGETS} targets)"); ax.set_ylim(0, 1.05); ax.legend(fontsize=8)
    savefig(fig, "fig5_2_feature_collision_success")
    plt.close(fig)
