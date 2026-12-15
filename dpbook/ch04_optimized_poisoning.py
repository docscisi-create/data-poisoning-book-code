"""Chapter 4: optimisation-based (gradient) poisoning of logistic regression,
and a subpopulation attack.

The attacker solves a bi-level problem: choose poison points that maximise the
validation loss of the model that the victim will train on them.  For
L2-regularised logistic regression the gradient of the validation loss with
respect to a poison point follows from the implicit-function theorem:
    dV/dx_p = - dV/dtheta^T  H^{-1}  d^2 l_p / (dtheta dx_p)."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer, load_digits, make_classification
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dpbook.common import mpl, save_json, savefig

LAM = 1.0  # L2 strength on w (sum-of-losses objective)


def fit_lr(X, y, lam=LAM, theta0=None):
    d = X.shape[1]
    Xb = np.hstack([X, np.ones((len(X), 1))])

    def f(t):
        z = Xb @ t
        loss = np.sum(np.logaddexp(0, z) - y * z) + 0.5 * lam * t[:d] @ t[:d]
        g = Xb.T @ (expit(z) - y)
        g[:d] += lam * t[:d]
        return loss, g

    t0 = np.zeros(d + 1) if theta0 is None else theta0
    return minimize(f, t0, jac=True, method="L-BFGS-B").x


def accuracy(theta, X, y):
    return float((((X @ theta[:-1] + theta[-1]) > 0).astype(int) == y).mean())


def val_loss_grad_theta(theta, Xv, yv):
    Xb = np.hstack([Xv, np.ones((len(Xv), 1))])
    return Xb.T @ (expit(Xb @ theta) - yv) / len(yv)


def poison_gradient(theta, X, y, xp, yp, Xv, yv, lam=LAM):
    """Gradient of the mean validation log-loss with respect to the poison point xp."""
    d = X.shape[1]
    Xall = np.vstack([X, xp[None]])
    Xb = np.hstack([Xall, np.ones((len(Xall), 1))])
    p = expit(Xb @ theta)
    H = (Xb * (p * (1 - p))[:, None]).T @ Xb
    H[:d, :d] += lam * np.eye(d)
    w = theta[:d]
    pp = expit(xp @ w + theta[-1])
    J = np.zeros((d + 1, d))
    J[:d] = (pp - yp) * np.eye(d) + pp * (1 - pp) * np.outer(xp, w)
    J[d] = pp * (1 - pp) * w
    dtheta_dx = -np.linalg.solve(H + 1e-8 * np.eye(d + 1), J)
    return val_loss_grad_theta(theta, Xv, yv) @ dtheta_dx


def craft_poisons(X, y, Xv, yv, k, lo, hi, steps=60, lr=0.5, rng=None, keep_paths=False):
    """Greedy: add poisons one by one, each optimised by projected gradient ascent.
    Each poison starts from a random training point with its label flipped."""
    Xp, yp, paths = np.empty((0, X.shape[1])), np.empty(0, dtype=int), []
    for _ in range(k):
        i = rng.integers(len(X))
        x, lab = X[i].copy(), 1 - y[i]
        path = [x.copy()]
        for _ in range(steps):
            Xtr, ytr = np.vstack([X, Xp, x[None]]), np.concatenate([y, yp, [lab]])
            th = fit_lr(Xtr, ytr)
            g = poison_gradient(th, np.vstack([X, Xp]), np.concatenate([y, yp]), x, lab, Xv, yv)
            x = np.clip(x + lr * g / (np.linalg.norm(g) + 1e-12), lo, hi)
            path.append(x.copy())
        Xp, yp = np.vstack([Xp, x]), np.append(yp, lab)
        paths.append(np.array(path))
    return (Xp, yp, paths) if keep_paths else (Xp, yp)


def random_flips(X, y, k, rng):
    idx = rng.choice(len(X), k, replace=False)
    return X[idx].copy(), 1 - y[idx]


def toy_experiment(plt):
    X, y = make_classification(n_samples=800, n_features=2, n_redundant=0, n_informative=2,
                               n_clusters_per_class=1, class_sep=1.0, random_state=7)
    X = StandardScaler().fit_transform(X)
    Xtr, ytr = X[:100], y[:100]
    Xv, yv = X[100:300], y[100:300]
    Xte, yte = X[300:], y[300:]
    lo, hi = X.min(0) - 0.5, X.max(0) + 0.5
    rng = np.random.default_rng(0)
    th0 = fit_lr(Xtr, ytr)
    Xp, yp, paths = craft_poisons(Xtr, ytr, Xv, yv, 10, lo, hi, steps=100, lr=0.25, rng=rng, keep_paths=True)
    curve_opt, curve_rand = [accuracy(th0, Xte, yte)], [accuracy(th0, Xte, yte)]
    rng2 = np.random.default_rng(1)
    for k in range(1, 11):
        th = fit_lr(np.vstack([Xtr, Xp[:k]]), np.concatenate([ytr, yp[:k]]))
        curve_opt.append(accuracy(th, Xte, yte))
        accs = []
        for _ in range(20):
            xr, yr = random_flips(Xtr, ytr, k, rng2)
            accs.append(accuracy(fit_lr(np.vstack([Xtr, xr]), np.concatenate([ytr, yr])), Xte, yte))
        curve_rand.append(float(np.mean(accs)))
    th1 = fit_lr(np.vstack([Xtr, Xp]), np.concatenate([ytr, yp]))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    xx = np.linspace(lo[0], hi[0], 200)
    for th, ls, lab in [(th0, "-", "clean boundary"), (th1, "--", "after 10 poisons")]:
        ax.plot(xx, -(th[0] * xx + th[2]) / th[1], ls, color="k", label=lab)
    ax.scatter(Xtr[:, 0], Xtr[:, 1], c=ytr, cmap="coolwarm", s=18, edgecolor="k", lw=0.3, label="training data")
    for pth, lab in zip(paths, yp):
        ax.plot(pth[:, 0], pth[:, 1], ":", color="gray", lw=0.8)
        ax.scatter(pth[-1, 0], pth[-1, 1], marker="X", s=90, c="red" if lab == 1 else "blue", edgecolor="k")
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    ax.set_title("Gradient-optimised poisons (X) and their paths"); ax.legend(fontsize=8, loc="lower left")
    ax = axes[1]
    ax.plot(range(11), curve_opt, "o-", label="optimised poisons")
    ax.plot(range(11), curve_rand, "s-", label="random label flips (mean of 20)")
    ax.set_xlabel("number of poison points added (training set = 100)"); ax.set_ylabel("test accuracy")
    ax.legend(fontsize=8)
    savefig(fig, "fig4_1_gradient_poisoning_toy")
    plt.close(fig)
    out = {"clean_acc": curve_opt[0], "acc_opt": curve_opt, "acc_random_mean": curve_rand}
    print("toy", out)
    return out


def breast_cancer_experiment(plt):
    d = load_breast_cancer()
    res = {}
    ks = [0, 4, 8, 16, 24, 32]
    for seed in [0, 1, 2]:
        X, Xte, y, yte = train_test_split(d.data, d.target, test_size=0.3, stratify=d.target, random_state=seed)
        sc = StandardScaler().fit(X)
        X, Xte = sc.transform(X), sc.transform(Xte)
        Xtr, Xv, ytr, yv = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
        lo, hi = Xtr.min(0), Xtr.max(0)
        rng = np.random.default_rng(seed)
        Xp, yp = craft_poisons(Xtr, ytr, Xv, yv, max(ks), lo, hi, steps=40, lr=1.0, rng=rng)
        for k in ks:
            th = fit_lr(np.vstack([Xtr, Xp[:k]]), np.concatenate([ytr, yp[:k]]))
            accs = []
            for _ in range(10):
                xr, yr = random_flips(Xtr, ytr, k, rng)
                accs.append(accuracy(fit_lr(np.vstack([Xtr, xr]), np.concatenate([ytr, yr])), Xte, yte))
            res.setdefault(k, {"opt": [], "rand": []})
            res[k]["opt"].append(accuracy(th, Xte, yte))
            res[k]["rand"].append(float(np.mean(accs)))
        n_train = len(ytr)
    out = {"n_train": n_train, "k": ks,
           "opt_mean": [round(float(np.mean(res[k]["opt"])), 4) for k in ks],
           "opt_std": [round(float(np.std(res[k]["opt"])), 4) for k in ks],
           "rand_mean": [round(float(np.mean(res[k]["rand"])), 4) for k in ks]}
    print("breast cancer", out)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    pct = np.array(ks) / n_train * 100
    ax.errorbar(pct, out["opt_mean"], yerr=out["opt_std"], marker="o", capsize=3, label="optimised poisons")
    ax.plot(pct, out["rand_mean"], "s-", label="random label flips")
    ax.set_xlabel("poison points as % of training set"); ax.set_ylabel("test accuracy")
    ax.legend(fontsize=8)
    savefig(fig, "fig4_2_gradient_poisoning_bc")
    plt.close(fig)
    return out


def subpopulation_experiment(plt):
    d = load_digits()
    rows = []
    for seed in [0, 1, 2]:
        X, Xte, y, yte = train_test_split(d.data, d.target, test_size=0.3, stratify=d.target, random_state=seed)
        sc = StandardScaler().fit(X)
        pca = PCA(30, random_state=seed).fit(sc.transform(X))
        km = KMeans(20, n_init=10, random_state=seed).fit(pca.transform(sc.transform(X)))
        ctr, cte = km.labels_, km.predict(pca.transform(sc.transform(Xte)))
        sizes = np.bincount(cte, minlength=20)
        for c in np.argsort(-sizes)[:3]:
            members = np.where(ctr == c)[0]
            major = np.bincount(y[members]).argmax()
            wrong = (major + 1) % 10
            for mult in [0, 0.5, 1.0, 2.0]:
                n = int(round(mult * len(members)))
                rng = np.random.default_rng(seed)
                pick = rng.choice(members, n, replace=True) if n else np.array([], int)
                Xp, yp = np.vstack([X, X[pick]]), np.concatenate([y, np.full(n, wrong)])
                for mname, model in [("LogReg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))),
                                     ("SVM-RBF", make_pipeline(StandardScaler(), SVC()))]:
                    pred = model.fit(Xp, yp).predict(Xte)
                    ins = cte == c
                    rows.append({"seed": seed, "cluster": int(c), "model": mname, "mult": mult,
                                 "poison_share": n / len(yp),
                                 "subpop_acc": float((pred[ins] == yte[ins]).mean()),
                                 "rest_acc": float((pred[~ins] == yte[~ins]).mean())})
    agg = {}
    for mname in ["LogReg", "SVM-RBF"]:
        for mult in [0, 0.5, 1.0, 2.0]:
            r = [x for x in rows if x["model"] == mname and x["mult"] == mult]
            agg[f"{mname}|{mult}"] = {k: round(float(np.mean([x[k] for x in r])), 4)
                                      for k in ["poison_share", "subpop_acc", "rest_acc"]}
    print("subpop", agg)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for mname, mk in [("LogReg", "o"), ("SVM-RBF", "s")]:
        m = [0, 0.5, 1.0, 2.0]
        ax.plot(m, [agg[f"{mname}|{x}"]["subpop_acc"] for x in m], mk + "-", label=f"{mname}: targeted cluster")
        ax.plot(m, [agg[f"{mname}|{x}"]["rest_acc"] for x in m], mk + "--", label=f"{mname}: rest of test set")
    ax.set_xlabel("poison copies / cluster size in training set"); ax.set_ylabel("accuracy")
    ax.legend(fontsize=8)
    savefig(fig, "fig4_3_subpopulation")
    plt.close(fig)
    return agg


if __name__ == "__main__":
    plt = mpl()
    out = {"toy": toy_experiment(plt), "breast_cancer": breast_cancer_experiment(plt),
           "subpopulation_digits": subpopulation_experiment(plt)}
    save_json(out, "ch04_optimized_poisoning.json")
