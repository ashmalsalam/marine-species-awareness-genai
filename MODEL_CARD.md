# Model card: Marine Species Awareness Content Assistant

**Author:** Ashmal Abdussalam P T (Reg. No. 2548346), M.Sc. Data Science, MDS510A-5. Seed 8346.

## Models
| Component | Description |
|---|---|
| Text generator | GPT-2 small fine-tuned on a marine-conservation corpus (lr 1e-5, 2 epochs) |
| Text analysis | Pretrained BERT base uncased, mean-pooled embeddings, logistic-regression on-domain classifier |
| Image models (trained from scratch) | Fully connected GAN, DCGAN (latent 100), conditional DCGAN, convolutional VAE (beta 0.5), CNN classifier |
| Image generator in the app | Pretrained Stable Diffusion v1.5 (not trained by me) |

## Intended use
Educational awareness material about common food-fish species and ocean conservation, produced as a university project. Output images are synthetic illustrations.

## Not intended for
Species identification in the field, stock assessment, legal or enforcement evidence, or any use that presents generated images as real specimens or photographs.

## Data
- **Text:** 1893 sentences from NOAA Fisheries public-domain pages plus 62 sentences written by me (split 1564 / 195 / 196).
- **Images:** Large-Scale Fish Dataset (Kaggle), 9 classes, 1000 training images at 64x64, 900 test images.

## Results (my runs)
| Measure | Result |
|---|---|
| GPT-2 validation perplexity | 73.23 before, 27.53 after |
| On-domain classifier accuracy | 0.987 |
| CNN test accuracy | 0.878 |
| Classifier accuracy on generated images | cGAN 0.46, VAE 0.23, Stable Diffusion 0.30 |
| Copying check (mean distance to nearest training image) | generated 0.105 vs training baseline 0.074 |

## Bias and limitations
- The fish images come from one collection with controlled lighting and plain backgrounds, so the CNN may not work on real market or underwater photos.
- Species coverage is limited to 9 species, mostly Mediterranean and Black Sea market fish. NOAA text mostly covers US species, so species facts in generated text may be about related species.
- Images are 64x64. Generated images are blurry, and the VAE scored near 0 on several classes (Sea Bass, Trout, Red Mullet).
- The DCGAN favours some classes (Sea Bass was 114 of 300 samples).
- GPT-2 can state wrong facts fluently. The refined prompt is not verified.
- Stable Diffusion results depend on the prompt and may not match the fish dataset's appearance.

## Misuse risks
Synthetic fish images could be passed off as real evidence of a species or catch, or used in misleading conservation or seafood claims. Mitigations: the app states that images are synthetic, and the report and README repeat this.

## Licences and sources
NOAA Fisheries text (US government, public domain), Large-Scale Fish Dataset (check licence on its Kaggle page), GPT-2, BERT and Stable Diffusion v1.5 (check each model's licence), NLTK Brown corpus (off-domain sentences for the classifier).
