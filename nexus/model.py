"""The forecasting networks. Both output a mean and a log sigma and are trained by Gaussian NLL.

mlp       two hidden layers of 32 units (simulations)
residual  a straight-line path plus a small residual network, for the stock study;
          the line starts at the least-squares solution, so the net learns what a line cannot
"""
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)


class MLP(nn.Module):
    def __init__(self, d, hidden=32):
        super().__init__()
        self.hidden1 = nn.Linear(d, hidden)
        self.hidden2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x):
        out = self.head(F.silu(self.hidden2(F.silu(self.hidden1(x)))))
        return out[:, 0], out[:, 1].clamp(-4, 3)

    def tunable(self):
        return [*self.hidden2.parameters(), *self.head.parameters()]


class Residual(nn.Module):
    def __init__(self, d, hidden=32, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(d, hidden)
        self.block = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.SiLU(),
                                   nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.skip = nn.Linear(d, 1)
        self.head = nn.Linear(hidden, 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        h = F.silu(self.inp(x))
        out = self.head(h + self.block(h))
        return self.skip(x)[:, 0] + out[:, 0], out[:, 1].clamp(-4, 3)

    def tunable(self):
        return [*self.block[4].parameters(), *self.skip.parameters(), *self.head.parameters()]


def nll(mu, log_sigma, y):
    """Gaussian negative log-likelihood without the constant."""
    return (log_sigma + 0.5 * ((y - mu) / log_sigma.exp()) ** 2).mean()


class Forecaster:
    """An ensemble of networks (one member is allowed) with input and output scaling.

    cost           training cost in sample-steps (rows times passes)
    cost_weighted  the same, multiplied by the share of parameters being trained
    """

    def __init__(self, kind="mlp", members=1, hidden=32, dropout=0.1, lr=2e-3, wd=1e-2, skip_lr=1.0, epochs=150,
                 patience=15, ft_epochs=60, ft_lr=1e-3, ft_stay_close=0.01, seed=0):
        self.kind, self.members, self.hidden, self.dropout = kind, members, hidden, dropout
        self.lr, self.wd, self.skip_lr, self.epochs, self.patience = lr, wd, skip_lr, epochs, patience
        self.ft_epochs, self.ft_lr, self.ft_stay_close, self.seed = ft_epochs, ft_lr, ft_stay_close, seed
        self.cost = self.cost_weighted = 0

    # ---------- data ----------
    def _inputs(self, X):
        return torch.tensor(((X - self.mx) / self.sx).clip(-8, 8), dtype=torch.float32)

    def _targets(self, y):
        return torch.tensor((y - self.my) / self.sy, dtype=torch.float32)

    # ---------- training ----------
    def fit(self, X, y):
        """1) train on the first 85%, use the latest 15% to find the best number of epochs;
        2) start again and train for that long on all rows, so the newest data are used."""
        self.cost = 0
        k = int(0.85 * len(y))
        best = self._train(X[:k], y[:k], [self.epochs] * self.members, X[k:], y[k:])
        self._train(X, y, best)
        self.cost_weighted = self.cost
        return self

    def _train(self, X, y, epochs, Xval=None, yval=None):
        """Train every member; return the best epoch of each (only meaningful with validation data)."""
        self.mx, self.sx = X.mean(0), X.std(0) + 1e-8
        self.my, self.sy = y.mean(), y.std() + 1e-8
        x, t = self._inputs(X), self._targets(y)
        val = None if Xval is None else (self._inputs(Xval), self._targets(yval))
        self.nets, best = [], []
        for m, n_epochs in enumerate(epochs):
            torch.manual_seed(1000 * self.seed + m)
            net = self._new_net(x, t)
            best.append(self._train_one(net, x, t, n_epochs, val))
            self.nets.append(net.eval())
        return best

    def _new_net(self, x, t):
        if self.kind == "mlp":
            return MLP(x.shape[1], self.hidden)
        net = Residual(x.shape[1], self.hidden, self.dropout)
        A = np.c_[x.numpy(), np.ones(len(t))].astype(float)
        beta = np.linalg.solve(A.T @ A + 1e-2 * np.eye(A.shape[1]), A.T @ t.numpy().astype(float))
        with torch.no_grad():
            net.skip.weight[:] = torch.tensor(beta[:-1], dtype=torch.float32)
            net.skip.bias[:] = float(beta[-1])
        return net

    def _optimiser(self, net):
        skip = [p for name, p in net.named_parameters() if name.startswith("skip")]
        rest = [p for name, p in net.named_parameters() if not name.startswith("skip")]
        groups = [dict(params=rest, weight_decay=self.wd)]
        if skip:   # the line starts near its optimum: no shrinkage, and its own speed
            groups.append(dict(params=skip, weight_decay=0.0, lr=self.lr * self.skip_lr))
        return torch.optim.AdamW(groups, lr=self.lr)

    def _train_one(self, net, x, t, n_epochs, val):
        opt = self._optimiser(net)
        best_loss, best_epoch = np.inf, 1
        for epoch in range(1, n_epochs + 1):
            net.train()
            for idx in torch.randperm(len(t)).split(64):
                opt.zero_grad()
                nll(*net(x[idx]), t[idx]).backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            self.cost += len(t)
            if val is not None:
                net.eval()
                with torch.no_grad():
                    loss = nll(*net(val[0]), val[1]).item()
                if loss < best_loss - 1e-4:
                    best_loss, best_epoch = loss, epoch
                elif epoch - best_epoch >= self.patience:
                    break
        return best_epoch

    def fine_tune(self, X, y):
        """A copy in which only the last hidden layer and the output layer(s) are updated.
        A small penalty keeps the weights near the old ones, because the new sample is small.
        The networks stay in evaluation mode, so dropout is off here."""
        new = copy.deepcopy(self)
        x, t = new._inputs(X), new._targets(y)
        for m, net in enumerate(new.nets):
            torch.manual_seed(1000 * self.seed + 500 + m)
            net.requires_grad_(False)
            params = net.tunable()
            for p in params:
                p.requires_grad_(True)
            old = [p.detach().clone() for p in params]
            opt = torch.optim.Adam(params, lr=self.ft_lr)
            for _ in range(self.ft_epochs):
                for idx in torch.randperm(len(t)).split(32):
                    opt.zero_grad()
                    drift = sum(((p - o) ** 2).sum() for p, o in zip(params, old))
                    (nll(*net(x[idx]), t[idx]) + self.ft_stay_close * drift).backward()
                    nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
            net.requires_grad_(True)
        share = sum(p.numel() for p in params) / sum(p.numel() for p in net.parameters())
        new.cost = self.ft_epochs * len(t) * len(new.nets)
        new.cost_weighted = new.cost * share
        return new

    # ---------- prediction ----------
    @torch.no_grad()
    def predict(self, X):
        """Mean and standard deviation of the equal-weight mixture of the members."""
        out = [net(self._inputs(X)) for net in self.nets]
        mu = np.stack([o[0].numpy() for o in out]).astype(float)
        var = np.exp(2 * np.stack([o[1].numpy() for o in out]).astype(float))
        return self.my + self.sy * mu.mean(0), self.sy * np.sqrt(var.mean(0) + mu.var(0))


class Linear:
    """Least squares with an intercept: the benchmark in the error test. `cols` selects features."""

    def __init__(self, cols=None):
        self.cols = cols

    def _design(self, X):
        X = X if self.cols is None else X[:, list(self.cols)]
        return np.c_[X, np.ones(len(X))]

    def fit(self, X, y):
        self.coef = np.linalg.lstsq(self._design(X), y, rcond=None)[0]
        return self

    def predict(self, X):
        return self._design(X) @ self.coef
