
# Marine Diffusion Experiment

## Configuration

- Random seed: 8346
- Image resolution: 64 x 64
- Diffusion training steps: 500
- Noise schedule: Cosine
- Training images: 1000

## Saved Generation Results

The project includes 20 saved diffusion image samples.

The filenames encode the following experiment parameters:

- Prompt identifiers: p0 to p4
- Guidance scales: 3.0 and 7.5
- Sampling steps: 25 and 50

Each combination has a saved PNG image.

## Evaluation

The recorded evaluation results are:

| Model | Recorded score |
|---|---:|
| cGAN | 0.4611 |
| VAE | 0.2300 |
| Stable Diffusion | 0.3000 |

These are preserved as recorded experimental values. The metric definition should be taken from the original evaluation implementation before interpreting them.

## Limitation

The saved diffusion directory contains generated PNG images, not model weights or a complete inference pipeline.

Therefore, this integration provides access to and comparison of saved diffusion samples. It does not claim to support generating new diffusion images.
