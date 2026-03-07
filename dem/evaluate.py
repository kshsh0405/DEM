#!/usr/bin/env python3
"""Evaluate a trained EWFM or SIR-EWFM checkpoint in the DEM framework.

Usage:
    # Evaluate last checkpoint (auto-detects model type from config)
    python dem/evaluate.py --ckpt dem_results/logs/train/runs/2026-03-04_11-38-42/checkpoints/last.ckpt

    # Specify GPU and number of seeds
    CUDA_VISIBLE_DEVICES=2 python dem/evaluate.py --ckpt <path> --n_seeds 3

    # Override sample counts
    python dem/evaluate.py --ckpt <path> --n_gen 1000 --n_gt 1000
"""

import argparse
import math
import sys
import os

import numpy as np
import torch
import rootutils

root = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

_original_torch_load = torch.load
torch.load = lambda *args, **kwargs: _original_torch_load(*args, **{**kwargs, "weights_only": False})

import ot as pot
from dem.energies.gmm_energy import GMM as GMMEnergy
from dem.models.components.ewfm_utils import ewfm_sample_fast
from dem.models.components.ema import EMAWrapper


def compute_w2(samples, gt_samples):
    a = pot.unif(samples.shape[0])
    b = pot.unif(gt_samples.shape[0])
    M = torch.cdist(samples.float(), gt_samples.float())
    M = (M ** 2).detach().cpu().numpy()
    w2_sq = pot.emd2(a, b, M, numItermax=int(1e7))
    return math.sqrt(max(w2_sq, 0.0))


def load_model_from_checkpoint(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)

    hparams = ckpt.get("hyper_parameters", {})
    state_dict = ckpt["state_dict"]

    sigma_prior = hparams.get("sigma_prior", 0.4)
    n_steps_eval = hparams.get("n_steps_eval", 200)

    is_sir = any("sir" in k.lower() for k in [
        hparams.get("_target_", ""),
        ckpt.get("datamodule_hyper_parameters", {}).get("_target_", ""),
    ])
    if not is_sir:
        for key in state_dict:
            if "sir" in key.lower():
                is_sir = True
                break

    model_type = "SIR-EWFM" if is_sir else "EWFM"

    energy_function = GMMEnergy(device=str(device))
    dim = energy_function.dimensionality

    from dem.models.components.mlp import MyMLP
    net = MyMLP(energy_function=energy_function)

    use_ema = hparams.get("use_ema", True)
    if use_ema:
        net = EMAWrapper(net)

    net_state = {}
    for k, v in state_dict.items():
        if k.startswith("net."):
            net_state[k[4:]] = v
    net.load_state_dict(net_state)
    net.to(device)
    net.eval()

    return net, energy_function, sigma_prior, n_steps_eval, dim, model_type


def evaluate_single_seed(net, energy_function, dim, sigma_prior, n_steps_eval,
                         device, n_gen, n_gt, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

    net.eval()
    with torch.no_grad():
        batch_size = min(1000, n_gen)
        all_samples = []
        remaining = n_gen
        while remaining > 0:
            n = min(batch_size, remaining)
            s = ewfm_sample_fast(net, dim, n, sigma_prior, device, n_steps=n_steps_eval)
            all_samples.append(s)
            remaining -= n
        samples = torch.cat(all_samples, dim=0)

    samples_norm = samples
    samples_unnorm = energy_function.unnormalize(samples_norm)

    with torch.no_grad():
        log_p = energy_function(samples_norm)
        nll = -log_p.mean().item()

    gt = energy_function.sample_test_set(n_gt)
    w2 = compute_w2(samples_unnorm.cpu(), gt.cpu())

    return {"nll": nll, "w2": w2, "samples_unnorm": samples_unnorm.cpu()}


def main():
    parser = argparse.ArgumentParser(description="Evaluate EWFM/SIR-EWFM checkpoint")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to .ckpt file")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--n_gen", type=int, default=1000, help="Generated samples for W2")
    parser.add_argument("--n_gt", type=int, default=1000, help="GT test samples for W2")
    parser.add_argument("--n_seeds", type=int, default=3, help="Number of random seeds")
    parser.add_argument("--save_plot", type=str, default=None)
    args = parser.parse_args()

    print(f"Loading checkpoint: {args.ckpt}")
    net, energy_fn, sigma_prior, n_steps_eval, dim, model_type = load_model_from_checkpoint(
        args.ckpt, args.device
    )

    print(f"  Model type:    {model_type}")
    print(f"  sigma_prior:   {sigma_prior}")
    print(f"  n_steps_eval:  {n_steps_eval}")
    print(f"  dim:           {dim}")
    print(f"  Protocol:      {args.n_gen} gen vs {args.n_gt} GT, {args.n_seeds} seeds")
    print()

    nlls, w2s = [], []
    last_samples = None

    for seed in range(args.n_seeds):
        print(f"--- Seed {seed} ---")
        result = evaluate_single_seed(
            net, energy_fn, dim, sigma_prior, n_steps_eval,
            args.device, args.n_gen, args.n_gt, seed,
        )
        nlls.append(result["nll"])
        w2s.append(result["w2"])
        last_samples = result["samples_unnorm"]
        print(f"  NLL = {result['nll']:.4f},  W2 = {result['w2']:.4f}")

    nll_mean, nll_std = np.mean(nlls), np.std(nlls)
    w2_mean, w2_std = np.mean(w2s), np.std(w2s)

    print(f"\n{'='*55}")
    print(f"  {model_type} Results ({args.n_seeds} seeds, {args.n_gen} gen / {args.n_gt} GT):")
    print(f"  NLL:  {nll_mean:.2f} +/- {nll_std:.2f}")
    print(f"  W2:   {w2_mean:.2f} +/- {w2_std:.2f}")
    print(f"{'='*55}")
    print(f"\n  Paper reference (Table 1, GMM-40):")
    print(f"    EWFM:  NLL 7.05+/-0.04, W2 4.95+/-0.45")
    print(f"    iEWFM: NLL 7.08+/-0.02, W2 6.64+/-0.20")
    print(f"    iDEM:  NLL 6.96+/-0.07, W2 7.42+/-3.44")
    print(f"    FAB:   NLL 7.14+/-0.01, W2 12.0+/-5.73")

    if last_samples is not None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            gt_plot = energy_fn.sample_test_set(2000).cpu().numpy()
            samples_plot = last_samples[:2000].numpy()

            save_path = args.save_plot or args.ckpt.replace(".ckpt", "_eval.png")
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))

            axes[0].scatter(gt_plot[:, 0], gt_plot[:, 1], s=1, alpha=0.5)
            axes[0].set_title("Ground Truth")
            axes[0].set_aspect("equal")
            axes[0].set_xlim(-60, 60)
            axes[0].set_ylim(-60, 60)

            axes[1].scatter(samples_plot[:, 0], samples_plot[:, 1], s=1, alpha=0.5)
            axes[1].set_title(f"{model_type} (NLL={nll_mean:.2f}, W2={w2_mean:.2f})")
            axes[1].set_aspect("equal")
            axes[1].set_xlim(-60, 60)
            axes[1].set_ylim(-60, 60)

            plt.tight_layout()
            plt.savefig(save_path, dpi=150)
            print(f"\nPlot saved to: {save_path}")
        except Exception as e:
            print(f"\nSkipping plot: {e}")

    print("\nDone.")


if __name__ == "__main__":
    main()
