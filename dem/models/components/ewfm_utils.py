"""Energy-Weighted Flow Matching (EWFM) utilities.

Sample buffer and fixed-step ODE solvers for EWFM training within the DEM framework.
All functions use the DEM convention: net(t, x).

Supports both standard distributions (GMM) and molecule systems (DW-4, LJ-13/55)
via optional remove_mean projection and MeanFreePrior.
"""

import math

import torch

from dem.utils.data_utils import remove_mean


class EWFMSampleBuffer:
    """Buffer storing proposal samples with precomputed log-proposal-densities and log-probs.

    Stores (x, log q_proposal(x), log p_target(x)) for importance-weighted training.
    """

    def __init__(self, samples, log_proposal, log_probs):
        assert samples.shape[0] == log_proposal.shape[0] == log_probs.shape[0]
        self.samples = samples
        self.log_proposal = log_proposal
        self.log_probs = log_probs
        self.size = samples.shape[0]

    def sample_batch(self, batch_size):
        idx = torch.randint(0, self.size, (batch_size,))
        return self.samples[idx], self.log_proposal[idx], self.log_probs[idx]

    @staticmethod
    def from_prior(dim, buffer_size, energy_function, sigma_prior=1.0, device="cpu",
                   prior=None):
        """Build initial buffer from a prior distribution.

        If `prior` is provided (e.g. MeanFreePrior for molecules), uses it for
        sampling and log_prob. Otherwise falls back to standard N(0, sigma^2 I).
        """
        if prior is not None:
            samples = prior.sample(buffer_size).to(device)
            log_prior = prior.log_prob(samples)
        else:
            samples = torch.randn(buffer_size, dim, device=device) * sigma_prior
            s2 = sigma_prior ** 2
            log_prior = (
                -0.5 * (samples ** 2).sum(dim=-1) / s2
                - 0.5 * dim * math.log(2 * math.pi * s2)
            )
        with torch.no_grad():
            log_probs = energy_function(samples)
        return EWFMSampleBuffer(samples, log_prior, log_probs)


def _exact_divergence(v, x):
    """Exact divergence via diagonal Jacobian entries. O(D) backward passes."""
    D = x.shape[-1]
    div = torch.zeros(x.shape[0], 1, device=x.device)
    for i in range(D):
        retain = i < D - 1
        (grad_i,) = torch.autograd.grad(
            v[:, i].sum(), x, retain_graph=retain, create_graph=False
        )
        div[:, 0] += grad_i[:, i]
    return div


@torch.no_grad()
def ewfm_sample_fast(net, dim, n_samples, sigma_prior, device, n_steps=200,
                     prior=None, n_particles=None, n_spatial_dim=None):
    """Fixed-step midpoint sampling (no log-prob). Uses net(t, x) convention.

    For molecule systems, pass prior (MeanFreePrior) and n_particles/n_spatial_dim
    to apply remove_mean projection at each step.
    """
    B = n_samples
    dt = 1.0 / n_steps
    is_molecule = n_particles is not None

    if prior is not None:
        x = prior.sample(B).to(device)
    else:
        x = torch.randn(B, dim, device=device) * sigma_prior

    for i in range(n_steps):
        t_val = i * dt
        t_i = torch.full((B,), t_val, device=device)
        v_start = net(t_i, x)

        x_mid = x + v_start * (dt * 0.5)
        if is_molecule:
            x_mid = remove_mean(x_mid, n_particles, n_spatial_dim)
        t_mid = torch.full((B,), t_val + dt * 0.5, device=device)
        v_mid = net(t_mid, x_mid)

        x = x + v_mid * dt
        if is_molecule:
            x = remove_mean(x, n_particles, n_spatial_dim)

    return x


def ewfm_sample_and_log_prob_fast(net, dim, n_samples, sigma_prior, device, n_steps=100,
                                  prior=None, n_particles=None, n_spatial_dim=None):
    """Fixed-step midpoint sampling with exact divergence for log-prob computation.

    Uses exact divergence for low-D systems (dim <= 10) to avoid Hutchinson noise
    that corrupts importance weights. Uses net(t, x) convention.

    For molecule systems, pass prior (MeanFreePrior) and n_particles/n_spatial_dim.
    """
    B = n_samples
    D = dim
    dt = 1.0 / n_steps
    use_exact = D <= 10
    is_molecule = n_particles is not None

    if prior is not None:
        x = prior.sample(B).to(device)
        x0 = x.clone()
    else:
        x = torch.randn(B, D, device=device) * sigma_prior
        x0 = x.clone()
    delta_logp = torch.zeros(B, device=device)

    for i in range(n_steps):
        t_val = i * dt
        t_i = torch.full((B,), t_val, device=device)

        with torch.no_grad():
            v_start = net(t_i, x)

        x_mid = x + v_start.detach() * (dt * 0.5)
        if is_molecule:
            x_mid = remove_mean(x_mid, n_particles, n_spatial_dim)
        t_mid = torch.full((B,), t_val + dt * 0.5, device=device)

        with torch.enable_grad():
            x_mid_in = x_mid.detach().requires_grad_(True)
            v_mid = net(t_mid, x_mid_in)

            if use_exact:
                div = _exact_divergence(v_mid, x_mid_in).squeeze(-1)
            else:
                eps = torch.randn_like(x_mid_in)
                (vjp,) = torch.autograd.grad(
                    v_mid, x_mid_in, eps, create_graph=False
                )
                div = (vjp * eps).sum(dim=-1)

        x = x + v_mid.detach() * dt
        if is_molecule:
            x = remove_mean(x, n_particles, n_spatial_dim)
        delta_logp = delta_logp + div.detach() * dt

    if prior is not None:
        log_prior = prior.log_prob(x0)
    else:
        s2 = sigma_prior ** 2
        log_prior = (
            -0.5 * (x0 ** 2).sum(dim=-1) / s2
            - 0.5 * D * math.log(2 * math.pi * s2)
        )
    log_q = log_prior - delta_logp

    return x.detach(), log_q.detach()
