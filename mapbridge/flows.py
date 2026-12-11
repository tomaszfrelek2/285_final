"""Flow matching (noise -> map) and the map bridge (previous hypothesis -> map).

Notation follows the report:
    source x0 : Gaussian noise z0 (base model) or previous hypothesis h (bridge)
    target x1 : ground-truth complete map
    path      : x_s = (1 - s) x0 + s x1 + gamma(s) z
    schedule  : "bb" (default, Brownian bridge)  gamma(s) = sigma * sqrt(s (1 - s))
                "sq" (old runs)                   gamma(s) = sigma * s (1 - s)

Why "bb": the bridge source h is (nearly) binary. With gamma = sigma s (1 - s) the noise
shrinks as fast as the signal s (x1 - h), so for every s > 0 the network can read x1 - h
off its input and the learned velocity at the starting point I_0 = h is ~0: the bridge
copies h. With gamma ~ sqrt(s (1 - s)) the noise dominates near s = 0, so the network has
to predict E[x1 - h | h, y] from the observations, which is the update we want.
Network heads (stochastic-interpolant parameterization, Albergo et al. 2023):
    v_theta   ~ E[x1 - x0 | x_s]          (velocity of the straight part)
    eta_theta ~ E[z | x_s]                (denoiser of the bridge noise)
Drift of the probability-flow ODE: b = v + gamma'(s) * eta.
SDE sampling with diffusion eps(s) = kappa * gamma(s):
    dX = (b - kappa * eta) ds + sqrt(2 * kappa * gamma(s)) dW
For the base model (sigma = 0) only the velocity head is used.
"""
import contextlib

import torch

NOISE, PREV = 0, 1  # source flags


def sampling_precision(device, enabled=True):
    """Half-precision context for sampling on GPU: bfloat16 on Ampere or newer,
    float16 on older GPUs such as the T4 (about 2x faster there). No-op on CPU."""
    if not enabled or device != "cuda" or not torch.cuda.is_available():
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def gamma(s, sigma, schedule="sq"):
    if schedule == "bb":
        return sigma * torch.sqrt((s * (1.0 - s)).clamp_min(0.0))
    return sigma * s * (1.0 - s)


def dgamma(s, sigma):
    """Derivative of the "sq" schedule (the "bb" sampler below does not need it)."""
    return sigma * (1.0 - 2.0 * s)


def _b(s, x):
    return s.view(-1, *([1] * (x.dim() - 1)))


def loss_weights(m, known_weight=0.1):
    """Focus the loss on cells that are still unobserved; observed cells are
    overwritten at sampling time anyway."""
    return (1.0 - m) + known_weight * m


def flow_loss(net, x0, x1, cond, flag, sigma=0.0, eta_weight=1.0, known_weight=0.1, schedule="sq"):
    """Regression loss for one batch.

    x0, x1 : (B, 1, H, W) source and target
    cond   : (B, 3, H, W) = [o_t, m_t, dm_t]
    flag   : (B,) long, NOISE or PREV
    sigma  : bridge noise scale; per-sample tensor (B,) or float (0 for noise sources)
    schedule : "bb" or "sq", see the module docstring
    """
    B = x1.shape[0]
    s = torch.rand(B, device=x1.device)
    sig = torch.as_tensor(sigma, device=x1.device, dtype=x1.dtype).expand(B)
    z = torch.randn_like(x1)
    xs = (1 - _b(s, x1)) * x0 + _b(s, x1) * x1 + _b(gamma(s, sig, schedule), x1) * z
    out = net(torch.cat([xs, cond], dim=1), s, flag)
    v, eta = out[:, :1], out[:, 1:2]
    w = loss_weights(cond[:, 1:2], known_weight)
    loss_v = (w * (v - (x1 - x0)) ** 2).mean()
    # the denoiser head is only meaningful where the path actually has noise
    has_noise = (sig > 0).float().view(B, 1, 1, 1)
    loss_eta = (has_noise * w * (eta - z) ** 2).mean()
    return loss_v + eta_weight * loss_eta, {"loss_v": loss_v.item(), "loss_eta": loss_eta.item()}


@torch.no_grad()
def integrate(net, x_start, source, cond, flag, n_steps, s_start=0.0,
              sigma=0.0, kappa=0.0, generator=None):
    """Euler / Euler-Maruyama integration from s_start to 1.

    x_start : state at s_start
    source  : the s = 0 endpoint (noise z0 or previous hypothesis h), used to keep
              observed cells on their known path: (1 - s) * source + s * o
    cond    : [o, m, dm]; flag: int
    Returns the final state with observed cells set exactly, clamped to [-1, 1].
    """
    o, m = cond[:, :1], cond[:, 1:2]
    B = x_start.shape[0]
    fl = torch.full((B,), flag, dtype=torch.long, device=x_start.device)
    ts = torch.linspace(s_start, 1.0, n_steps + 1, device=x_start.device)
    x = x_start
    for i in range(n_steps):
        s, s_next = ts[i], ts[i + 1]
        ds = s_next - s
        out = net(torch.cat([x, cond], dim=1), s.expand(B), fl).float()
        v = out[:, :1]
        if flag == PREV and sigma > 0:
            eta = out[:, 1:2]
            drift = v + dgamma(s, sigma) * eta
            if kappa > 0:
                drift = drift - kappa * eta
                noise = torch.randn(x.shape, device=x.device, generator=generator)
                x = x + drift * ds + torch.sqrt(2 * kappa * gamma(s, sigma) * ds) * noise
            else:
                x = x + drift * ds
        else:
            x = x + v * ds
        x = (1 - m) * x + m * ((1 - s_next) * source + s_next * o)
    return ((1 - m) * x + m * o).clamp(-1.0, 1.0)


# ---------------------------------------------------------------- update rules
# Each returns new hypotheses (K, 1, H, W) given the condition for the current step.

def sample_scratch(net, cond, K, n_steps, generator=None):
    """Baseline: fresh samples from noise (what all prior map predictors do)."""
    c = cond.expand(K, -1, -1, -1)
    z0 = torch.randn((K, 1, *cond.shape[-2:]), device=cond.device, generator=generator)
    return integrate(net, z0, z0, c, NOISE, n_steps)


def sample_sdedit(net, h_prev, cond, n_steps, s_start=0.5, generator=None):
    """Training-free warm start: partially re-noise the previous hypothesis along the
    noise->data path, then integrate the base model from s_start to 1."""
    K = h_prev.shape[0]
    c = cond.expand(K, -1, -1, -1)
    z0 = torch.randn(h_prev.shape, device=cond.device, generator=generator)
    x_start = (1 - s_start) * z0 + s_start * h_prev
    return integrate(net, x_start, z0, c, NOISE, n_steps, s_start=s_start)


def sample_bridge(net, h_prev, cond, n_steps, sigma=0.0, kappa=0.0, generator=None, schedule="sq"):
    """The proposed update: transport each previous hypothesis with the map bridge."""
    K = h_prev.shape[0]
    c = cond.expand(K, -1, -1, -1)
    if schedule == "bb":
        return integrate_bb(net, h_prev, c, n_steps, sigma=sigma, kappa=kappa, generator=generator)
    return integrate(net, h_prev, h_prev, c, PREV, n_steps, sigma=sigma, kappa=kappa, generator=generator)


@torch.no_grad()
def integrate_bb(net, h, cond, n_steps, sigma=1.0, kappa=0.0, generator=None):
    """Sampler for the Brownian-bridge schedule (DDIM-style, no singular gamma').

    The source h is known at sampling time, so each step predicts the target,
        x1_hat = h + v_theta(I_s, s),
    recovers the noise in the current state,
        z_hat = (I_s - (1 - s) h - s x1_hat) / gamma(s)      (fresh noise at s = 0),
    and jumps to
        I_s' = (1 - s') h + s' x1_hat + c z_hat + sqrt(kappa * var_a) eps,
    where var_a = sigma^2 (s' - s)(1 - s') / (1 - s) is the Brownian-bridge posterior
    variance and c = sqrt(gamma(s')^2 - kappa * var_a).  kappa = 0 is deterministic after
    the first step (DDIM); kappa = 1 is ancestral sampling of the bridge posterior.
    The last step lands on x1_hat.
    """
    kappa = float(min(max(kappa, 0.0), 1.0))
    o, m = cond[:, :1], cond[:, 1:2]
    B = h.shape[0]
    fl = torch.full((B,), PREV, dtype=torch.long, device=h.device)
    ts = torch.linspace(0.0, 1.0, n_steps + 1, device=h.device)
    x = h
    for i in range(n_steps):
        s, s_next = ts[i], ts[i + 1]
        out = net(torch.cat([x, cond], dim=1), s.expand(B), fl).float()
        x1_hat = (h + out[:, :1]).clamp(-1.0, 1.0)
        x1_hat = (1 - m) * x1_hat + m * o
        g, g_next = gamma(s, sigma, "bb"), gamma(s_next, sigma, "bb")
        eps = torch.randn(x.shape, device=x.device, generator=generator)
        if g > 0:
            z_hat = (x - (1 - s) * h - s * x1_hat) / g
        else:
            z_hat = eps
            eps = torch.randn(x.shape, device=x.device, generator=generator)
        var_a = sigma ** 2 * (s_next - s) * (1 - s_next) / (1 - s)
        c = torch.sqrt((g_next ** 2 - kappa * var_a).clamp_min(0.0))
        x = (1 - s_next) * h + s_next * x1_hat + c * z_hat + torch.sqrt(kappa * var_a) * eps
        x = (1 - m) * x + m * ((1 - s_next) * h + s_next * o)
    return ((1 - m) * x + m * o).clamp(-1.0, 1.0)
