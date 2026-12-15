"""Chapter 7: poisoning federated learning.  A FedAvg simulation on MNIST with
20 clients, 4 of them malicious, under two attacks (label flipping and a scaled
backdoor update) and six aggregation rules."""
import numpy as np

from dpbook.common import _torch, add_patch, load_images, mpl, save_json, savefig, set_seed

N_CLIENTS, N_BAD, ROUNDS, LOCAL_EPOCHS, LR, BATCH = 20, 4, 30, 1, 0.05, 64
TARGET = 0


def make_mlp():
    torch = _torch()
    nn = torch.nn
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))


def get_vec(m):
    torch = _torch()
    return torch.nn.utils.parameters_to_vector(m.parameters()).detach().clone()


def set_vec(m, v):
    torch = _torch()
    torch.nn.utils.vector_to_parameters(v, m.parameters())


def local_train(model, X, Y, seed):
    torch = _torch()
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    lossf = torch.nn.CrossEntropyLoss()
    for _ in range(LOCAL_EPOCHS):
        perm = torch.randperm(len(Y), generator=g)
        for i in range(0, len(Y), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            lossf(model(X[b]), Y[b]).backward()
            opt.step()


# ---------------------------------------------------------------- aggregators
def agg_mean(U, **_):
    return U.mean(0)


def agg_median(U, **_):
    return U.median(0).values


def agg_trimmed(U, beta=N_BAD, **_):
    s = U.sort(0).values
    return s[beta:len(U) - beta].mean(0)


def agg_krum(U, f=N_BAD, **_):
    torch = _torch()
    d = torch.cdist(U, U) ** 2
    k = len(U) - f - 2
    scores = d.sort(1).values[:, 1:k + 1].sum(1)
    return U[scores.argmin()]


def agg_normclip(U, **_):
    n = U.norm(dim=1, keepdim=True)
    tau = n.median()
    return (U * (tau / n).clamp(max=1.0)).mean(0)


def agg_fltrust(U, server_update=None, **_):
    torch = _torch()
    cos = torch.nn.functional.cosine_similarity(U, server_update[None], dim=1)
    ts = cos.clamp(min=0)
    if ts.sum() == 0:
        return torch.zeros_like(server_update)
    scaled = U * (server_update.norm() / U.norm(dim=1, keepdim=True))
    return (ts[:, None] * scaled).sum(0) / ts.sum()


AGGS = {"FedAvg (mean)": agg_mean, "Coordinate median": agg_median, "Trimmed mean": agg_trimmed,
        "Krum": agg_krum, "Norm clipping": agg_normclip, "FLTrust": agg_fltrust}


def simulate(attack, agg_name, seed, data):
    torch = _torch()
    set_seed(seed)
    x, y, xt, yt = data
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))[:N_CLIENTS * 3000]
    parts = perm.reshape(N_CLIENTS, 3000)
    root = rng.permutation(len(y))[-100:]            # FLTrust server root set (100 clean samples)
    tens = lambda a: torch.from_numpy(a.astype(np.float32) / 255.0)
    Xt, Yt = tens(xt), torch.from_numpy(yt)
    Xtrig = tens(add_patch(xt[yt != TARGET]))
    clients = []
    for c in range(N_CLIENTS):
        xc, yc = x[parts[c]].copy(), y[parts[c]].copy()
        bad = c < N_BAD and attack != "none"
        if bad and attack == "label_flip":
            yc = 9 - yc
        if bad and attack == "backdoor":
            k = len(yc) // 2
            xc[:k] = add_patch(xc[:k]); yc[:k] = TARGET
        clients.append((tens(xc), torch.from_numpy(yc), bad))
    Xr, Yr = tens(x[root]), torch.from_numpy(y[root])
    glob = make_mlp()
    hist = []
    for r in range(ROUNDS):
        g0 = get_vec(glob)
        ups = []
        for c, (Xc, Yc, bad) in enumerate(clients):
            m = make_mlp(); set_vec(m, g0.clone())
            local_train(m, Xc, Yc, seed * 1000 + r * 50 + c)
            u = get_vec(m) - g0
            if bad and attack == "backdoor":
                u = u * (N_CLIENTS / N_BAD)          # model-replacement boost
            ups.append(u)
        U = torch.stack(ups)
        m = make_mlp(); set_vec(m, g0.clone())
        local_train(m, Xr, Yr, seed + r)
        su = get_vec(m) - g0
        set_vec(glob, g0 + AGGS[agg_name](U, server_update=su))
        with torch.no_grad():
            acc = float((glob(Xt).argmax(1) == Yt).float().mean())
            asr = float((glob(Xtrig).argmax(1) == TARGET).float().mean())
        hist.append((acc, asr))
    return hist


if __name__ == "__main__":
    plt = mpl()
    data = load_images("mnist")
    res = {}
    for attack in ["none", "label_flip", "backdoor"]:
        for agg in AGGS:
            hs = [simulate(attack, agg, s, data) for s in [0, 1]]
            h = np.array(hs)                        # seeds x rounds x 2
            res[f"{attack}|{agg}"] = {"acc_curve": h[:, :, 0].mean(0).round(4).tolist(),
                                      "asr_curve": h[:, :, 1].mean(0).round(4).tolist(),
                                      "final_acc": round(float(h[:, -1, 0].mean()), 4),
                                      "final_asr": round(float(h[:, -1, 1].mean()), 4)}
            print(attack, agg, res[f"{attack}|{agg}"]["final_acc"], res[f"{attack}|{agg}"]["final_asr"], flush=True)
    res["setup"] = {"clients": N_CLIENTS, "malicious": N_BAD, "rounds": ROUNDS, "samples_per_client": 3000,
                    "local_epochs": LOCAL_EPOCHS, "lr": LR, "batch": BATCH, "seeds": [0, 1],
                    "backdoor_boost": N_CLIENTS / N_BAD, "fltrust_root": 100}
    save_json(res, "ch07_federated.json")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (attack, metric, title) in zip(axes, [("label_flip", "acc_curve", "Label flipping: test accuracy"),
                                                  ("backdoor", "acc_curve", "Backdoor: test accuracy"),
                                                  ("backdoor", "asr_curve", "Backdoor: attack success rate")]):
        for agg in AGGS:
            ax.plot(range(1, ROUNDS + 1), res[f"{attack}|{agg}"][metric], label=agg)
        ax.set_title(title, fontsize=10); ax.set_xlabel("round")
    axes[0].legend(fontsize=7)
    savefig(fig, "fig7_1_federated")
    plt.close(fig)
