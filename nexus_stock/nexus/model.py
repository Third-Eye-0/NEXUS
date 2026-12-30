"""The forecasting network: a linear skip path plus a small residual MLP, averaged over an ensemble.

mean      = linear(x) + net(x)     the linear part starts at the least-squares solution,
                                   so the network only learns what a line cannot explain
log sigma = its own output         so the interval can be wide on risky days
"""
import copy
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)


class Net(nn.Module):
    def __init__(self, d, hidden=32, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(d, hidden)
        self.block = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.SiLU(),
                                   nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.skip = nn.Linear(d, 1)
        self.head = nn.Linear(hidden, 2)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, x):
        h = torch.nn.functional.silu(self.inp(x))
        out = self.head(h + self.block(h))
        return self.skip(x)[:, 0] + out[:, 0], out[:, 1].clamp(-4, 3)


def nll(mu, ls, y):
    return (ls + 0.5 * ((y - mu) / ls.exp()) ** 2).mean()


class Forecaster:
    """Ensemble of Nets. Also counts training cost in sample-steps."""

    def __init__(self, members=5, hidden=32, dropout=0.1, lr=2e-3, wd=1e-2, epochs=150, patience=15, skip_lr=1.0, seed=0):
        self.p = dict(members=members, hidden=hidden, dropout=dropout, lr=lr, wd=wd,
                      epochs=epochs, patience=patience, skip_lr=skip_lr, seed=seed)
        self.cost = 0

    def _t(self, X, y=None):
        x = torch.tensor(((X - self.mx) / self.sx).clip(-8, 8), dtype=torch.float32)
        return x if y is None else (x, torch.tensor((y - self.my) / self.sy, dtype=torch.float32))

    def fit(self, X, y):
        """Two stages: (1) hold out the latest 15% to find how long to train;
        (2) train again for that long on ALL rows, so the most recent data are not wasted."""
        k = int(0.85 * len(y)); self.cost = 0
        epochs = self._train(X[:k], y[:k], [self.p["epochs"]] * self.p["members"], X[k:], y[k:])
        self._train(X, y, epochs)
        return self

    def _train(self, X, y, epochs, Xv=None, yv=None):
        self.mx, self.sx = X.mean(0), X.std(0) + 1e-8
        self.my, self.sy = y.mean(), y.std() + 1e-8
        x, t = self._t(X, y); n = len(t)
        A = np.c_[x.numpy(), np.ones(n)].astype(float)
        beta = np.linalg.solve(A.T @ A + 1e-2 * np.eye(A.shape[1]), A.T @ t.numpy())
        self.nets, chosen = [], []
        for m, max_epochs in enumerate(epochs):
            torch.manual_seed(1000 * self.p["seed"] + m)
            net = Net(x.shape[1], self.p["hidden"], self.p["dropout"])
            with torch.no_grad():
                net.skip.weight[:] = torch.tensor(beta[:-1], dtype=torch.float32)
                net.skip.bias[:] = float(beta[-1])
            # the linear part starts near its optimum, so it moves slowly and is not shrunk to zero
            skip = list(net.skip.parameters()); rest = [q for nm, q in net.named_parameters() if not nm.startswith("skip")]
            opt = torch.optim.AdamW([dict(params=rest, weight_decay=self.p["wd"]),
                                     dict(params=skip, weight_decay=0.0, lr=self.p["lr"] * self.p["skip_lr"])], lr=self.p["lr"])
            best, best_epoch, bad = np.inf, 1, 0
            for e in range(1, max_epochs + 1):
                net.train()
                for idx in torch.randperm(n).split(64):
                    opt.zero_grad(); nll(*net(x[idx]), t[idx]).backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                self.cost += n
                if Xv is not None:
                    net.eval()
                    with torch.no_grad():
                        v = nll(*net(self._t(Xv)), self._t(Xv, yv)[1]).item()
                    if v < best - 1e-4:
                        best, best_epoch, bad = v, e, 0
                    else:
                        bad += 1
                        if bad >= self.p["patience"]:
                            break
            chosen.append(best_epoch); net.eval(); self.nets.append(net)
        return chosen

    def fine_tune(self, X, y, epochs=60, lr=1e-3, stay_close=0.01):
        """Copy, then update only the last hidden layer and the output layers.
        A penalty keeps weights near the old ones because the new sample is small."""
        new = copy.deepcopy(self); new.cost = 0
        x, t = new._t(X, y)
        for m, net in enumerate(new.nets):
            torch.manual_seed(7000 + m)
            for q in net.parameters():
                q.requires_grad_(False)
            ps = [*net.block[4].parameters(), *net.skip.parameters(), *net.head.parameters()]
            for q in ps:
                q.requires_grad_(True)
            old = [q.detach().clone() for q in ps]
            opt = torch.optim.Adam(ps, lr=lr)
            for _ in range(epochs):
                for idx in torch.randperm(len(t)).split(32):
                    opt.zero_grad()
                    loss = nll(*net(x[idx]), t[idx]) + stay_close * sum(((a - b) ** 2).sum() for a, b in zip(ps, old))
                    loss.backward(); nn.utils.clip_grad_norm_(ps, 1.0); opt.step()
                new.cost += len(t)
            net.eval()
        return new

    @torch.no_grad()
    def predict(self, X):
        """Mean and sd of the equal-weight mixture of the members."""
        out = [n(self._t(X)) for n in self.nets]
        mu = np.stack([o[0].numpy() for o in out]).astype(float)
        var = np.stack([o[1].exp().numpy() for o in out]).astype(float) ** 2
        return self.my + self.sy * mu.mean(0), self.sy * np.sqrt(var.mean(0) + mu.var(0))


class Linear:
    """Least squares. With HAR columns it is the standard volatility benchmark."""

    def __init__(self, cols=None):
        self.cols = cols

    def _a(self, X):
        X = X if self.cols is None else X[:, self.cols]
        return np.c_[X, np.ones(len(X))]

    def fit(self, X, y):
        self.b = np.linalg.lstsq(self._a(X), y, rcond=None)[0]
        return self

    def predict(self, X):
        return self._a(X) @ self.b
