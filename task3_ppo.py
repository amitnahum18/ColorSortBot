"""Small CPU PPO core for Task 3; action likelihood matches tanh-squashed actions."""
from __future__ import annotations

from pathlib import Path
import numpy as np


class MLP:
    def __init__(self, ni: int, nh: int, no: int, rng: np.random.Generator):
        self.w1 = rng.normal(0, np.sqrt(2 / ni), (ni, nh)); self.b1 = np.zeros(nh)
        self.w2 = rng.normal(0, np.sqrt(2 / nh), (nh, nh)); self.b2 = np.zeros(nh)
        self.w3 = rng.normal(0, .01, (nh, no)); self.b3 = np.zeros(no)

    def forward(self, x):
        x = np.asarray(x, dtype=np.float64)
        h1 = np.tanh(x @ self.w1 + self.b1)
        h2 = np.tanh(h1 @ self.w2 + self.b2)
        return (x, h1, h2), h2 @ self.w3 + self.b3

    def backward(self, cache, grad):
        x, h1, h2 = cache
        gw3 = h2.T @ grad; gb3 = grad.sum(axis=0)
        gh2 = grad @ self.w3.T * (1 - h2 * h2)
        gw2 = h1.T @ gh2; gb2 = gh2.sum(axis=0)
        gh1 = gh2 @ self.w2.T * (1 - h1 * h1)
        gw1 = x.T @ gh1; gb1 = gh1.sum(axis=0)
        return {"w1": gw1, "b1": gb1, "w2": gw2, "b2": gb2,
                "w3": gw3, "b3": gb3}

    def params(self):
        return {k: v for k, v in vars(self).items() if isinstance(v, np.ndarray)}


def squashed_log_prob(latent, mean, log_std):
    """Log density after a=tanh(z), including the change-of-variables term."""
    latent = np.asarray(latent, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    ls = np.asarray(log_std, dtype=np.float64)
    normal = -.5 * (((latent - mean) / np.exp(ls)) ** 2 + 2 * ls + np.log(2 * np.pi))
    jacobian = np.log(np.maximum(1. - np.tanh(latent) ** 2, 1e-6))
    return np.sum(normal - jacobian, axis=-1)


def clipped_policy_loss_and_mean_grad(latent, mean, log_std, old_logp,
                                      advantages, clip=.2):
    """PPO clipped policy loss and exact d(loss)/d(actor mean)."""
    latent = np.asarray(latent, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    old_logp = np.asarray(old_logp, dtype=np.float64)
    advantages = np.asarray(advantages, dtype=np.float64)
    logp = squashed_log_prob(latent, mean, log_std)
    ratio = np.exp(np.clip(logp - old_logp, -30., 30.))
    clipped = np.clip(ratio, 1. - clip, 1. + clip)
    surrogate = np.minimum(ratio * advantages, clipped * advantages)
    loss = -float(np.mean(surrogate))
    active = ((advantages >= 0) & (ratio < 1. + clip)) | ((advantages < 0) & (ratio > 1. - clip))
    dloss_dlogp = np.where(active, -advantages * ratio / len(advantages), 0.)
    # d log N(z; mu,sigma) / d mu = (z-mu)/sigma^2.
    dloss_dmean = dloss_dlogp[:, None] * (latent - mean) / np.exp(2 * log_std)
    return loss, dloss_dmean, ratio


def bc_loss_and_mean_grad(mean, target_actions, weights=None):
    """MSE BC loss in executed tanh-action space and its actor-mean gradient."""
    mean = np.asarray(mean, dtype=np.float64)
    target = np.asarray(target_actions, dtype=np.float64)
    pred = np.tanh(mean)
    weights = np.ones_like(pred) if weights is None else np.asarray(weights, dtype=np.float64)
    loss = float(np.mean(weights * (pred - target) ** 2))
    grad = 2 * weights * (pred - target) * (1 - pred * pred) / pred.size
    return loss, grad


class PPOAgent:
    def __init__(self, obs_size: int, action_size: int = 4, hidden: int = 64, seed: int = 7):
        self.rng = np.random.default_rng(seed)
        self.actor = MLP(obs_size, hidden, action_size, self.rng)
        self.critic = MLP(obs_size, hidden, 1, self.rng)
        self.log_std = np.full(action_size, -.9, dtype=np.float64)
        self.m = {}; self.v = {}; self.t = {}
        for group, params in (("actor", self.actor.params()), ("critic", self.critic.params()),
                              ("log_std", {"p": self.log_std})):
            for key, param in params.items():
                name = f"{group}/{key}"
                self.m[name] = np.zeros_like(param); self.v[name] = np.zeros_like(param); self.t[name] = 0

    def act(self, obs, deterministic=False):
        _, raw_mean = self.actor.forward(np.asarray(obs)[None, :])
        mean = raw_mean[0]
        latent = mean.copy() if deterministic else mean + np.exp(self.log_std) * self.rng.normal(size=mean.shape)
        action = np.tanh(latent)
        _, value = self.critic.forward(np.asarray(obs)[None, :])
        return action.astype(np.float32), latent.astype(np.float32), float(value[0, 0]), float(squashed_log_prob(latent, mean, self.log_std))

    def value(self, obs):
        return float(self.critic.forward(np.asarray(obs)[None, :])[1][0, 0])

    def behavior_clone(self, observations, target_actions, epochs=200, batch=128,
                       sample_weights=None, learning_rate=6e-4, return_history=False):
        observations = np.asarray(observations, dtype=np.float64)
        target_actions = np.asarray(target_actions, dtype=np.float64)
        if observations.ndim != 2 or target_actions.shape != (len(observations), len(self.log_std)):
            raise ValueError("BC arrays have incompatible shapes")
        weights = (np.ones(len(observations), dtype=np.float64) if sample_weights is None
                   else np.asarray(sample_weights, dtype=np.float64))
        if weights.shape != (len(observations),) or not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError("sample_weights must be a finite positive vector with one entry per observation")
        weights = weights / weights.mean()
        order = np.arange(len(observations)); losses = []; epoch_losses = []
        for _ in range(epochs):
            self.rng.shuffle(order)
            before = len(losses)
            for start in range(0, len(order), batch):
                ix = order[start:start + batch]; x = observations[ix]; target = target_actions[ix]
                cache, mean = self.actor.forward(x)
                row_weights = np.repeat(weights[ix, None], target.shape[1], axis=1)
                loss, grad = bc_loss_and_mean_grad(mean, target, row_weights)
                grads = self.actor.backward(cache, grad)
                for key, param in self.actor.params().items():
                    self._adam(f"actor/{key}", param, grads[key], learning_rate)
                losses.append(loss)
            epoch_losses.append(float(np.mean(losses[before:])))
        for key in list(self.m):
            if key.startswith("actor/"):
                self.m[key].fill(0); self.v[key].fill(0); self.t[key] = 0
        self.log_std[:] = -.9
        mean_loss = float(np.mean(losses))
        return (mean_loss, epoch_losses) if return_history else mean_loss

    def _adam(self, group, param, grad, lr):
        self.t[group] += 1
        self.m[group] = .9 * self.m[group] + .1 * grad
        self.v[group] = .999 * self.v[group] + .001 * grad * grad
        mhat = self.m[group] / (1 - .9 ** self.t[group])
        vhat = self.v[group] / (1 - .999 ** self.t[group])
        param -= lr * mhat / (np.sqrt(vhat) + 1e-8)

    def update(self, obs, latent, old_logp, advantages, returns, teacher_actions,
               epochs=6, batch=64, clip=.2, bc_coef=.5, target_kl=None):
        obs = np.asarray(obs, dtype=np.float64); latent = np.asarray(latent, dtype=np.float64)
        old_logp = np.asarray(old_logp, dtype=np.float64); advantages = np.asarray(advantages, dtype=np.float64)
        returns = np.asarray(returns, dtype=np.float64); teacher = np.asarray(teacher_actions, dtype=np.float64)
        if not (len(obs) == len(latent) == len(old_logp) == len(advantages) == len(returns) == len(teacher)):
            raise ValueError("PPO batch fields must have the same length")
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        order = np.arange(len(obs)); losses = []; stop_early = False
        for _ in range(epochs):
            self.rng.shuffle(order)
            for start in range(0, len(order), batch):
                ix = order[start:start + batch]; x = obs[ix]; z = latent[ix]; adv = advantages[ix]
                cache, mean = self.actor.forward(x)
                ploss, pgrad, ratio = clipped_policy_loss_and_mean_grad(z, mean, self.log_std, old_logp[ix], adv, clip)
                new_logp = squashed_log_prob(z, mean, self.log_std)
                log_ratio = np.clip(new_logp - old_logp[ix], -30., 30.)
                approx_kl = float(np.mean(np.expm1(log_ratio) - log_ratio))
                clip_fraction = float(np.mean(np.abs(ratio - 1.) > clip))
                _, bcgrad = bc_loss_and_mean_grad(mean, teacher[ix])
                pgrad_norm = float(np.linalg.norm(pgrad))
                bcgrad_norm = float(np.linalg.norm(bcgrad))
                actor_grads = self.actor.backward(cache, pgrad + bc_coef * bcgrad)
                for k, param in self.actor.params().items():
                    self._adam(f"actor/{k}", param, actor_grads[k], 3e-5)
                active = ((adv >= 0) & (ratio < 1. + clip)) | ((adv < 0) & (ratio > 1. - clip))
                coeff = np.where(active, -adv * ratio / len(ix), 0.)
                dlogstd = np.sum(coeff[:, None] * (((z - mean) ** 2) / np.exp(2 * self.log_std) - 1), axis=0)
                self._adam("log_std/p", self.log_std, dlogstd, 3e-4)
                self.log_std[:] = np.clip(self.log_std, -2.5, .35)
                vcache, pred = self.critic.forward(x); err = pred[:, 0] - returns[ix]
                vgrads = self.critic.backward(vcache, (2. * err / len(ix))[:, None])
                for k, param in self.critic.params().items():
                    self._adam(f"critic/{k}", param, vgrads[k], 7e-4)
                losses.append({"policy_loss": ploss, "value_loss": float(np.mean(err * err)),
                               "bc_loss": bc_loss_and_mean_grad(mean, teacher[ix])[0],
                               "mean_ratio": float(np.mean(ratio)),
                               "approx_kl": approx_kl,
                               "clip_fraction": clip_fraction,
                               "action_std_mean": float(np.mean(np.exp(self.log_std))),
                               "policy_mean_grad_norm": pgrad_norm,
                               "bc_mean_grad_norm": bcgrad_norm,
                               "scaled_bc_to_policy_grad_ratio": float(bc_coef * bcgrad_norm / max(pgrad_norm, 1e-12))})
                if target_kl is not None and approx_kl > target_kl:
                    stop_early = True
                    break
            if stop_early:
                break
        return losses

    def save(self, path):
        data = {f"actor_{k}": v for k, v in self.actor.params().items()}
        data.update({f"critic_{k}": v for k, v in self.critic.params().items()})
        data["log_std"] = self.log_std
        data["format_version"] = np.array([1], dtype=np.int32)
        np.savez(path, **data)

    def load(self, path):
        with np.load(path) as data:
            if int(data["format_version"][0]) != 1:
                raise ValueError("unsupported Task 3 checkpoint format")
            for group, module in (("actor", self.actor), ("critic", self.critic)):
                for key, param in module.params().items():
                    param[:] = data[f"{group}_{key}"]
            self.log_std[:] = data["log_std"]


def finite_difference_self_test(seed=19, eps=1e-6):
    """Small deterministic numerical checks; no MuJoCo stepping or training."""
    rng = np.random.default_rng(seed)
    n, dim = 5, 4
    latent = rng.normal(0, .3, (n, dim)); mean = rng.normal(0, .2, (n, dim))
    log_std = np.full(dim, -.7); old = squashed_log_prob(latent, mean - .08, log_std)
    adv = np.array([.8, -.6, 1.2, -.4, .5])
    loss, grad, ratios = clipped_policy_loss_and_mean_grad(latent, mean, log_std, old, adv)
    numeric = np.zeros_like(mean)
    for index in np.ndindex(mean.shape):
        plus = mean.copy(); minus = mean.copy(); plus[index] += eps; minus[index] -= eps
        lp = clipped_policy_loss_and_mean_grad(latent, plus, log_std, old, adv)[0]
        lm = clipped_policy_loss_and_mean_grad(latent, minus, log_std, old, adv)[0]
        numeric[index] = (lp - lm) / (2 * eps)
    p = np.tanh(mean); target = rng.uniform(-.9, .9, (n, dim)); weights = rng.uniform(.5, 2, (n, dim))
    bl, bg = bc_loss_and_mean_grad(mean, target, weights); bnum = np.zeros_like(mean)
    for index in np.ndindex(mean.shape):
        plus = mean.copy(); minus = mean.copy(); plus[index] += eps; minus[index] -= eps
        bnum[index] = (bc_loss_and_mean_grad(plus, target, weights)[0] - bc_loss_and_mean_grad(minus, target, weights)[0]) / (2 * eps)
    net = MLP(6, 8, 4, rng); x = rng.normal(size=(n, 6)); cache, out = net.forward(x)
    g = rng.normal(size=out.shape); grads = net.backward(cache, g)
    checks = []
    for name in net.params():
        param = net.params()[name]
        for index in np.ndindex(param.shape):
            original = param[index]; param[index] = original + eps; plus = float(np.sum(net.forward(x)[1] * g))
            param[index] = original - eps; minus = float(np.sum(net.forward(x)[1] * g))
            param[index] = original
            checks.append(abs((plus - minus) / (2 * eps) - grads[name][index]))
    return {"ppo_loss": loss, "ppo_grad_max_abs_error": float(np.max(np.abs(grad - numeric))),
            "bc_loss": bl, "bc_grad_max_abs_error": float(np.max(np.abs(bg - bnum))),
            "mlp_grad_max_abs_error": max(checks), "action_max_abs": float(np.max(np.abs(np.tanh(latent)))),
            "finite_outputs": bool(np.isfinite(np.r_[ratios, grad.ravel(), bg.ravel()]).all()),
            "all_checks_pass": bool(np.max(np.abs(grad - numeric)) < 2e-6 and
                                     np.max(np.abs(bg - bnum)) < 2e-6 and max(checks) < 2e-5)}


if __name__ == "__main__":
    import json
    print(json.dumps(finite_difference_self_test(), indent=2))
