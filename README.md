# Noise-resilient qGAN experiments

Trains quantum and classical generators to learn a 2D Gaussian on an 8 x 8 grid (64 probabilities, 6 qubits), and studies the effect of depolarizing noise.

## What is compared

| Part | Options |
|---|---|
| Generator | QCNN-style ansatz, EfficientSU2, classical MLP |
| Objective | WGAN-GP, MMD (quantum or classical kernel) |

## Results logged at p_error = 0.02

Copied from the end of `outputs_logs.txt` (mean ± std). The log labels these as 5 runs averaged.

| Model | WS distance | Relative entropy | KS p-value |
|---|---|---|---|
| QCNN_WGAN-GP | 0.0030 ± 0.0003 | 0.5146 ± 0.0287 | 0.1144 ± 0.0678 |
| EffSU2_WGAN-GP_R8 | 0.0046 ± 0.0004 | 0.7176 ± 0.0381 | 0.0053 ± 0.0150 |
| QCNN_Q-MMD-GAN | 0.0047 ± 0.0003 | 0.5076 ± 0.0282 | 0.2514 ± 0.1038 |
| EffSU2_Q-MMD-GAN_R8 | 0.0041 ± 0.0003 | 0.2451 ± 0.0170 | 0.0151 ± 0.0212 |
| Classical_WGAN-GP | 0.0038 ± 0.0003 | 0.6887 ± 0.0365 | 0.0113 ± 0.0206 |
| Classical_MMD-GAN | 0.0046 ± 0.0004 | 0.3069 ± 0.0232 | 0.2707 ± 0.1261 |

No model is best on all three metrics.

![Fidelity against noise](Output%20Images/FidelityvsNoise%20curves.png)

## Known limitations

- `wasserstein_distance` and `ks_2samp` receive the two lists of probability values, not weighted grid points. They ignore where on the grid each probability sits, so they do not measure the distance between the 2D distributions.
- In `train_wgan_gp`, the gradient penalty interpolates between the grid samples and themselves, so it is evaluated only at grid points.
- The results above should be treated as preliminary until these are fixed and the experiments rerun.

## Running

Open `PyTorch_qGAN.ipynb`. It was written for Google Colab and saves checkpoints to Google Drive.
