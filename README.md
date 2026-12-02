# Marine Species Awareness Content Assistant

ESE Assessment A, MDS510A-5 Applied Generative AI. Ashmal Abdussalam P T, Reg. No. 2548346.

A prompt is refined by a fine-tuned GPT-2, drawn by Stable Diffusion, and the app then shows a from-scratch CNN's predicted species and the BERT similarity between the user prompt and the refined prompt.

## Personal parameters
| Seed | Top-k | Fine-tune lr | Resolution | GAN latent | VAE beta | Diffusion T / schedule | N images | Twist |
|---|---|---|---|---|---|---|---|---|
| 8346 | 40 | 1e-5 | 64x64 | 100 | 0.5 | 500 / cosine | 1000 | Conditional GAN |

## Contents
- `ESE_Applied_GenAI_Marine.ipynb`: the full notebook (Part 1 text, Part 2 images). Runs top to bottom on a fresh Colab T4.
- `app.py`, `requirements.txt`: Gradio integration app.
- `src/`, `evaluation/`, `docs/`, `assets/`: helper modules, saved evaluation results, diffusion samples, notes.
- `data/`: `my_sentences.txt` (62 sentences I wrote, kept separate), `train.txt`, `val.txt`, `test.txt`.
- `MODEL_CARD.md`, `AI_USE.md`, `docs/responsible_ai.md`.

## Run it
1. Open the notebook in Colab (GPU), add `KAGGLE_USERNAME` and `KAGGLE_KEY` in Colab Secrets, and put `my_sentences.txt` in `MyDrive/ese_genai/`.
2. Run all cells. Weights are saved to `MyDrive/ese_genai/`.
3. To launch the app: mount Drive, `pip install -r requirements.txt`, then `python app.py` and open the printed `gradio.live` link.

No tokens are stored in this repository. Tokens live in Colab Secrets.

## Key results
| Measure | Result |
|---|---|
| GPT-2 validation perplexity | 73.23 to 27.53 |
| On-domain classifier | 0.987 |
| CNN test accuracy | 0.878 |
| Classifier accuracy on generated images | cGAN 0.46, VAE 0.23, Stable Diffusion 0.30 |

## Data and licences
NOAA Fisheries public-domain text; Large-Scale Fish Dataset (Kaggle); GPT-2, BERT, Stable Diffusion v1.5 pretrained models (used only where the brief names them). Generated images are synthetic and for education only.
