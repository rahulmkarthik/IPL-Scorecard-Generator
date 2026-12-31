"""Hierarchical (partially pooled) multinomial-logit model of ball outcomes.

    logit_k(ball) = alpha_k + sigma_bat_k * z_bat[batter, k] + sigma_bowl_k * z_bowl[bowler, k]
    z ~ Normal(0, 1)   sigma_k ~ HalfNormal(0.5)   alpha_k ~ Normal(0, 2)   (class 0 "dot" = reference)

The per-class sigma is learned from the data: a small sigma pools every player hard toward the
league rate; players with few balls get a posterior close to the prior, players with many balls
move away from it. Fit by NUTS (numpyro, JAX on CPU) on (batter, bowler) pair counts.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin
from numpyro.infer import MCMC, NUTS

from .data import K

numpyro.set_host_device_count(1)


def _model(bat_idx, bowl_idx, counts, n_bat, n_bowl):
    alpha = numpyro.sample("alpha", dist.Normal(0, 2).expand([K - 1]).to_event(1))
    s_bat = numpyro.sample("s_bat", dist.HalfNormal(0.5).expand([K - 1]).to_event(1))
    s_bowl = numpyro.sample("s_bowl", dist.HalfNormal(0.5).expand([K - 1]).to_event(1))
    z_bat = numpyro.sample("z_bat", dist.Normal(0, 1).expand([n_bat, K - 1]).to_event(2))
    z_bowl = numpyro.sample("z_bowl", dist.Normal(0, 1).expand([n_bowl, K - 1]).to_event(2))
    eta = alpha + s_bat * z_bat[bat_idx] + s_bowl * z_bowl[bowl_idx]
    logits = jnp.concatenate([jnp.zeros((eta.shape[0], 1)), eta], axis=1)
    numpyro.factor("lik", jnp.sum(counts * jax.nn.log_softmax(logits, axis=1)))


@dataclass
class BayesModel:
    batters: list[str]
    bowlers: list[str]
    alpha: np.ndarray  # (S, K-1)
    s_bat: np.ndarray
    s_bowl: np.ndarray
    z_bat: np.ndarray  # (S, n_bat, K-1)
    z_bowl: np.ndarray
    diagnostics: dict

    def _index(self, names, lookup):
        idx = {n: i for i, n in enumerate(lookup)}
        return np.array([idx.get(n, -1) for n in names], dtype=int)

    def predict(self, df: pd.DataFrame, draws: int | None = None) -> np.ndarray:
        """Posterior-predictive outcome probabilities (mean over draws of the softmax).
        Players not seen in training get z = 0, i.e. the model's median player.
        ``draws`` uses that many draws spread evenly over the chain."""
        return self.predict_pairs(df["batter"].to_numpy(), df["bowler"].to_numpy(), draws)

    def predict_pairs(self, batters, bowlers, draws: int | None = None) -> np.ndarray:
        bi, wi = self._index(batters, self.batters), self._index(bowlers, self.bowlers)
        if draws is not None and draws < 1:
            raise ValueError("draws must be at least 1")
        total = self.alpha.shape[0]
        S = total if draws is None else min(draws, total)
        out = np.zeros((len(bi), K))
        for s in np.linspace(0, total - 1, S).round().astype(int):
            zb = np.where(bi[:, None] >= 0, self.z_bat[s][bi], 0.0)
            zw = np.where(wi[:, None] >= 0, self.z_bowl[s][wi], 0.0)
            eta = self.alpha[s] + self.s_bat[s] * zb + self.s_bowl[s] * zw
            lg = np.concatenate([np.zeros((len(bi), 1)), eta], axis=1)
            lg -= lg.max(axis=1, keepdims=True)
            p = np.exp(lg)
            out += p / p.sum(axis=1, keepdims=True)
        return out / S

    def save(self, path):
        np.savez_compressed(
            path, batters=np.array(self.batters), bowlers=np.array(self.bowlers),
            alpha=self.alpha, s_bat=self.s_bat, s_bowl=self.s_bowl,
            z_bat=self.z_bat.astype(np.float32), z_bowl=self.z_bowl.astype(np.float32),
        )

    @classmethod
    def load(cls, path) -> BayesModel:
        f = np.load(path, allow_pickle=False)
        return cls(list(f["batters"]), list(f["bowlers"]), f["alpha"], f["s_bat"], f["s_bowl"],
                   f["z_bat"].astype(float), f["z_bowl"].astype(float), {})


def _player_convergence(s, spread, z):
    """Worst cases over the player effects ``spread * z``, the quantity the model uses, and over
    raw ``z``. Undefined (constant) entries are counted, not skipped."""
    out = {}
    for label, x in (("effect", s[spread][:, None, :] * s[z]), ("z", s[z])):
        ess = np.asarray(effective_sample_size(x[None])).ravel()
        rhat = np.asarray(split_gelman_rubin(x[None])).ravel()
        out[label] = {
            "n": int(ess.size), "n_undefined": int(np.sum(~np.isfinite(ess) | ~np.isfinite(rhat))),
            "min_ess": float(np.nanmin(ess)), "p5_ess": float(np.nanpercentile(ess, 5)),
            "max_split_rhat": float(np.nanmax(rhat)),
            "p99_split_rhat": float(np.nanpercentile(rhat, 99)),
            "n_rhat_above_1_05": int(np.sum(rhat > 1.05))}
    return out


def fit(train: pd.DataFrame, warmup: int = 300, draws: int = 200, seed: int = 0) -> BayesModel:
    """Fit on CPU. Players with few balls are kept: they are the point of partial pooling."""
    if train.empty:
        raise ValueError("no training deliveries")
    jax.config.update("jax_platform_name", "cpu")
    batters = sorted(train["batter"].unique())
    bowlers = sorted(train["bowler"].unique())
    bi = pd.Categorical(train["batter"], categories=batters).codes
    wi = pd.Categorical(train["bowler"], categories=bowlers).codes
    pair = pd.DataFrame({"b": bi, "w": wi, "y": train["y"].to_numpy()})
    agg = pair.groupby(["b", "w", "y"]).size().unstack(fill_value=0)
    agg = agg.reindex(columns=range(K), fill_value=0)
    b_idx = agg.index.get_level_values(0).to_numpy()
    w_idx = agg.index.get_level_values(1).to_numpy()
    counts = agg.to_numpy(dtype=np.float32)
    mcmc = MCMC(NUTS(_model, target_accept_prob=0.85), num_warmup=warmup, num_samples=draws,
                num_chains=1, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), jnp.asarray(b_idx), jnp.asarray(w_idx),
             jnp.asarray(counts), len(batters), len(bowlers))
    s = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    extra = mcmc.get_extra_fields()
    conv = {}
    for name in ("alpha", "s_bat", "s_bowl"):
        chain = s[name][None]  # (1 chain, draws, K-1); R-hat is the split-chain version
        conv[name] = {"min_ess": float(np.min(effective_sample_size(chain))),
                      "max_split_rhat": float(np.max(split_gelman_rubin(chain)))}
    conv["batters"] = _player_convergence(s, "s_bat", "z_bat")
    conv["bowlers"] = _player_convergence(s, "s_bowl", "z_bowl")
    diag = {"convergence": conv,
        "n_balls": len(train), "n_pairs": len(agg), "n_batters": len(batters),
        "n_bowlers": len(bowlers), "divergences": int(np.sum(extra["diverging"])),
        "mean_s_bat": s["s_bat"].mean(0).round(3).tolist(),
        "mean_s_bowl": s["s_bowl"].mean(0).round(3).tolist(),
    }
    return BayesModel(batters, bowlers, s["alpha"], s["s_bat"], s["s_bowl"], s["z_bat"],
                      s["z_bowl"], diag)
