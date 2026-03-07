"""SIR-EWFM: Sampling Importance Resampling + Flow Matching.

Core idea: instead of passing importance weights into the gradient
(weighted CFM loss), consume the weights at the *resampling* stage
and then train with a standard, unweighted CFM loss.

  1. Buffer holds (x, log_q, log_p) — same as EWFM.
  2. Each mini-batch: compute weights w ∝ p(x)/q(x), then resample
     M indices with replacement proportional to w.
  3. Run standard CFM loss on the resampled samples (weight = 1/M).

Benefits over EWFM:
  - No weight clipping → no bias from truncating extreme weights.
  - No single sample can dominate the gradient (each contributes 1/M).
  - The ESS of the resampled set equals M (by construction).

Iterative structure (iSIR-EWFM) works the same as iEWFM:
  prior → buffer → SIR-train → refresh buffer with current model → repeat.
"""

import math
import time
from typing import Any, Dict, Optional

import hydra
import numpy as np
import ot as pot
import torch
from lightning import LightningModule
from lightning.pytorch.loggers import WandbLogger
from torchmetrics import MeanMetric
from tqdm import tqdm

from dem.energies.base_energy_function import BaseEnergyFunction
from dem.utils.logging_utils import fig_to_image

from .components.cnf import CNF
from .components.distribution_distances import (
    compute_distribution_distances,
    compute_full_dataset_distribution_distances,
)
from .components.ema import EMAWrapper
from .components.ewfm_utils import (
    EWFMSampleBuffer,
    ewfm_sample_and_log_prob_fast,
    ewfm_sample_fast,
)


def get_wandb_logger(loggers):
    for logger in loggers:
        if isinstance(logger, WandbLogger):
            return logger
    return None


class SIREWFMLitModule(LightningModule):
    """SIR-EWFM: importance weights consumed via resampling, not in gradients.

    The training_step resamples from the buffer proportional to
    importance weights, then computes a standard (unweighted) CFM loss.
    """

    def __init__(
        self,
        net: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        energy_function: BaseEnergyFunction,
        sigma_prior: float = 0.4,
        buffer_size: int = 5000,
        batch_size: int = 5000,
        refresh_every: int = 1,
        temperature: float = 1.0,
        eval_batch_size: int = 1000,
        use_ema: bool = True,
        compile: bool = False,
        n_steps_buffer: int = 100,
        n_steps_eval: int = 200,
        num_samples_to_save: int = 100000,
        scheduler=None,
        partial_prior=None,
        seed: int = None,
        nll_batch_size: int = 256,
        nll_integration_method: str = "dopri5",
        tol: float = 1e-5,
        use_exact_likelihood: bool = True,
        num_integration_steps: int = 1000,
        n_particles: int = None,
        n_spatial_dim: int = None,
    ):
        super().__init__()
        self.save_hyperparameters(logger=False)

        if seed is not None:
            import random
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

        self.net = net(energy_function=energy_function)
        if use_ema:
            self.net = EMAWrapper(self.net)

        self.energy_function = energy_function
        self.dim = energy_function.dimensionality
        self.sigma_prior = sigma_prior
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.refresh_every = refresh_every
        self.temperature = temperature
        self.eval_batch_size = eval_batch_size
        self.n_steps_buffer = n_steps_buffer
        self.n_steps_eval = n_steps_eval
        self.num_samples_to_save = num_samples_to_save
        self.nll_batch_size = nll_batch_size
        self.partial_prior = partial_prior

        self.is_molecule = n_particles is not None
        self.n_particles = n_particles
        self.n_spatial_dim = n_spatial_dim

        self.eval_cnf = CNF(
            self.net,
            is_diffusion=False,
            use_exact_likelihood=use_exact_likelihood,
            method=nll_integration_method,
            num_steps=num_integration_steps,
            atol=tol,
            rtol=tol,
        )

        self.train_loss_metric = MeanMetric()
        self.train_ess_metric = MeanMetric()
        self.val_nll_metric = MeanMetric()
        self.test_nll_metric = MeanMetric()
        self.val_energy_w2_metric = MeanMetric()

        self.buffer = None
        self.last_samples = None
        self.eval_step_outputs = []

        self._cached_sir_weights = None

    def setup(self, stage: str) -> None:
        from dem.energies.base_prior import MeanFreePrior, Prior

        if self.is_molecule:
            self.prior = MeanFreePrior(
                n_particles=self.n_particles,
                spatial_dim=self.n_spatial_dim,
                scale=self.sigma_prior,
                device=self.device,
            )
        else:
            self.prior = Prior(
                dim=self.dim, scale=self.sigma_prior, device=self.device
            )

        self.buffer = EWFMSampleBuffer.from_prior(
            self.dim,
            self.buffer_size,
            self.energy_function,
            sigma_prior=self.sigma_prior,
            device=self.device,
            prior=self.prior if self.is_molecule else None,
        )
        self._update_sir_weights()

        if self.hparams.compile and stage == "fit":
            if isinstance(self.net, EMAWrapper):
                self.net.model = torch.compile(self.net.model)
            else:
                self.net = torch.compile(self.net)

    def _update_sir_weights(self):
        """Precompute normalized SIR weights from the current buffer."""
        log_w = self.buffer.log_probs / self.temperature - self.buffer.log_proposal
        log_w = log_w - log_w.max()
        w = torch.exp(log_w)
        w = w / w.sum()
        self._cached_sir_weights = w.cpu()

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.net(t, x)

    def training_step(self, batch, batch_idx):
        from dem.utils.data_utils import remove_mean as _remove_mean

        # --- SIR: resample from buffer proportional to importance weights ---
        idx = torch.multinomial(
            self._cached_sir_weights, self.batch_size, replacement=True
        )
        x1 = self.buffer.samples[idx].to(self.device)

        ess = 1.0 / (self._cached_sir_weights**2).sum().item()

        # --- Standard (unweighted) CFM loss on resampled set ---
        B, D = x1.shape
        t = torch.rand(B, device=self.device)

        if self.is_molecule:
            x0 = self.prior.sample(B).to(self.device)
        else:
            x0 = torch.randn_like(x1) * self.sigma_prior

        t_exp = t.unsqueeze(-1)
        xt = (1.0 - t_exp) * x0 + t_exp * x1
        if self.is_molecule:
            xt = _remove_mean(xt, self.n_particles, self.n_spatial_dim)
        ut = x1 - x0

        vt = self.net(t, xt)

        loss = ((vt - ut) ** 2).sum(dim=-1).mean()

        self.train_loss_metric(loss)
        self.train_ess_metric(ess)
        self.log(
            "train/loss",
            self.train_loss_metric,
            on_step=False, on_epoch=True, prog_bar=True,
        )
        self.log(
            "train/ess",
            self.train_ess_metric,
            on_step=False, on_epoch=True, prog_bar=True,
        )

        return loss

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure):
        optimizer.step(closure=optimizer_closure)
        if self.hparams.use_ema:
            self.net.update_ema()

    def on_train_epoch_end(self) -> None:
        if self.current_epoch > 0 and self.current_epoch % self.refresh_every == 0:
            self._refresh_buffer()

        self._log_energy_w2()

    def _refresh_buffer(self):
        was_training = self.net.training
        self.net.eval()

        mol_kwargs = {}
        if self.is_molecule:
            mol_kwargs = dict(
                prior=self.prior,
                n_particles=self.n_particles,
                n_spatial_dim=self.n_spatial_dim,
            )

        chunks_x, chunks_logq, chunks_logp = [], [], []
        remaining = self.buffer_size
        chunk_sz = min(1000, remaining)

        while remaining > 0:
            n = min(chunk_sz, remaining)
            x1, log_q = ewfm_sample_and_log_prob_fast(
                self.net, self.dim, n, self.sigma_prior,
                self.device, n_steps=self.n_steps_buffer,
                **mol_kwargs,
            )
            with torch.no_grad():
                log_p = self.energy_function(x1)
            chunks_x.append(x1.detach())
            chunks_logq.append(log_q.detach())
            chunks_logp.append(log_p.detach())
            remaining -= n

        self.buffer = EWFMSampleBuffer(
            torch.cat(chunks_x),
            torch.cat(chunks_logq),
            torch.cat(chunks_logp),
        )
        self._update_sir_weights()

        if was_training:
            self.net.train()

    # ---- Everything below is identical to EWFMLitModule ----

    @torch.no_grad()
    def generate_samples(self, num_samples=None):
        num_samples = num_samples or self.eval_batch_size
        was_training = self.net.training
        self.net.eval()

        mol_kwargs = {}
        if self.is_molecule:
            mol_kwargs = dict(
                prior=self.prior,
                n_particles=self.n_particles,
                n_spatial_dim=self.n_spatial_dim,
            )

        samples = ewfm_sample_fast(
            self.net, self.dim, num_samples, self.sigma_prior,
            self.device, n_steps=self.n_steps_eval,
            **mol_kwargs,
        )

        if was_training:
            self.net.train()
        return samples

    def _log_energy_w2(self):
        data_set = self.energy_function.sample_test_set(self.eval_batch_size)
        if data_set is None:
            return

        gen_samples = self.generate_samples(self.eval_batch_size)
        gen_energies = self.energy_function(gen_samples)
        data_energies = self.energy_function(
            self.energy_function.normalize(data_set)
        )

        energy_w2 = pot.emd2_1d(
            data_energies.cpu().numpy(), gen_energies.cpu().numpy()
        )
        self.val_energy_w2_metric(energy_w2)
        self.log(
            "val/energy_w2",
            self.val_energy_w2_metric,
            on_step=False, on_epoch=True, prog_bar=True,
        )

        self.last_samples = gen_samples

    def compute_nll(self, samples: torch.Tensor):
        batch_size = self.nll_batch_size
        num_batches = math.ceil(len(samples) / float(batch_size))
        nlls = []

        for i in tqdm(range(num_batches)):
            start_idx = i * batch_size
            end_idx = start_idx + batch_size
            iter_samples = samples[start_idx:end_idx]

            aug_samples = torch.cat(
                [iter_samples, torch.zeros(iter_samples.shape[0], 1, device=samples.device)],
                dim=-1,
            )
            self.eval_cnf.nfe = 0.0
            aug_output = self.eval_cnf.integrate(aug_samples)[-1]
            x_0 = aug_output[..., :-1]
            logdetjac = aug_output[..., -1]
            log_p_0 = self.prior.log_prob(x_0) + logdetjac
            nlls.append(-log_p_0)

        return torch.cat(nlls, dim=0)

    def eval_step(self, prefix: str, batch, batch_idx):
        data_set = self.energy_function.sample_test_set(self.eval_batch_size)
        if data_set is None:
            return

        gen_samples = self.generate_samples(self.eval_batch_size)

        with torch.no_grad():
            log_p = self.energy_function(gen_samples)
            quick_nll = -log_p.mean()

        nll_metric = self.val_nll_metric if prefix == "val" else self.test_nll_metric
        nll_metric(quick_nll)
        self.log(
            f"{prefix}/nll", nll_metric,
            on_step=False, on_epoch=True, prog_bar=True,
        )

        gen_unnorm = self.energy_function.unnormalize(gen_samples)
        names, dists = compute_distribution_distances(
            gen_unnorm[:, None], data_set[:, None], self.energy_function,
        )
        names = [f"{prefix}/{name}" for name in names]
        d = dict(zip(names, dists))
        self.log_dict(d, sync_dist=True)

        self.eval_step_outputs.append({
            "gen_0": gen_samples,
            "data_0": self.energy_function.normalize(data_set),
        })

    def validation_step(self, batch, batch_idx):
        self.eval_step("val", batch, batch_idx)

    def test_step(self, batch, batch_idx):
        self.eval_step("test", batch, batch_idx)

    def eval_epoch_end(self, prefix: str):
        wandb_logger = get_wandb_logger(self.loggers)

        if len(self.eval_step_outputs) == 0:
            return

        if self.last_samples is not None and wandb_logger is not None:
            self.energy_function.log_on_epoch_end(
                self.last_samples,
                self.energy_function(self.last_samples),
                wandb_logger,
            )

        self.eval_step_outputs.clear()

    def on_validation_epoch_end(self) -> None:
        self.eval_epoch_end("val")

    def on_test_epoch_end(self) -> None:
        self.eval_epoch_end("test")

        self._log_energy_w2()

        batch_size = 1000
        final_samples = []
        n_batches = self.num_samples_to_save // batch_size
        print("Generating final SIR-EWFM samples...")
        for i in range(n_batches):
            start = time.time()
            samples = self.generate_samples(num_samples=batch_size)
            final_samples.append(samples)
            elapsed = time.time() - start
            if i % 10 == 0:
                print(f"  batch {i}/{n_batches} ({elapsed:.2f}s)")

        final_samples = torch.cat(final_samples, dim=0)

        test_set = self.energy_function.sample_test_set(-1, full=True)
        gen_unnorm = self.energy_function.unnormalize(final_samples)[:10000]
        names, dists = compute_full_dataset_distribution_distances(
            gen_unnorm[:, None], test_set[:, None], self.energy_function,
        )
        names = [f"test/full_batch/{name}" for name in names]
        d = dict(zip(names, dists))
        self.log_dict(d, sync_dist=True)
        print(f"Full batch 2-Wasserstein = {dists[1]}")

        output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
        path = f"{output_dir}/samples_{self.num_samples_to_save}.pt"
        torch.save(final_samples, path)
        print(f"Saved samples to {path}")

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = self.hparams.optimizer(
            params=self.trainer.model.parameters()
        )
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/nll",
                    "interval": "epoch",
                },
            }
        return {"optimizer": optimizer}
