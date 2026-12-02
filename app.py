"""Marine Species Awareness Assistant (integration app).
prompt -> fine-tuned GPT-2 refines it -> Stable Diffusion draws it -> CNN predicts the species
-> BERT similarity between the user prompt and the refined prompt.
Weights are read from Google Drive. No tokens are stored in this file."""
import os, re, json
import numpy as np
import tensorflow as tf
for g in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(g, True)      # TF and PyTorch share the GPU
import torch, gradio as gr
from PIL import Image
from transformers import GPT2LMHeadModel, GPT2TokenizerFast, AutoTokenizer, AutoModel
from diffusers import StableDiffusionPipeline

SEED, TOPK, RES = 8346, 40, 64                              # personal parameters (Reg. No. 2548346)
BASE = os.environ.get('MARINE_MODEL_DIR', '/content/drive/MyDrive/ese_genai')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
CLASSES = json.load(open(f'{BASE}/classes.json'))

tok = GPT2TokenizerFast.from_pretrained(f'{BASE}/gpt2_marine')
gpt2 = GPT2LMHeadModel.from_pretrained(f'{BASE}/gpt2_marine').to(DEVICE).eval()
btok = AutoTokenizer.from_pretrained('bert-base-uncased')
bert = AutoModel.from_pretrained('bert-base-uncased').to(DEVICE).eval()
cnn = tf.keras.models.load_model(f'{BASE}/cnn.keras', compile=False)
sd = StableDiffusionPipeline.from_pretrained('stable-diffusion-v1-5/stable-diffusion-v1-5', torch_dtype=torch.float16).to(DEVICE)
sd.set_progress_bar_config(disable=True)

@torch.no_grad()
def refine(prompt, max_new=40, temperature=0.8):
    """My own temperature + top-k sampler over GPT-2 logits (same as the notebook)."""
    g = torch.Generator(device=DEVICE).manual_seed(SEED)
    ids = tok(prompt, return_tensors='pt').input_ids.to(DEVICE)
    for _ in range(max_new):
        logits = gpt2(ids).logits[0, -1] / temperature
        logits = logits.masked_fill(logits < torch.topk(logits, TOPK).values[-1], float('-inf'))
        ids = torch.cat([ids, torch.multinomial(torch.softmax(logits, -1), 1, generator=g).view(1, 1)], 1)
    text = tok.decode(ids[0], skip_special_tokens=True)
    return ' '.join(re.split(r'(?<=[.!?])\s+', text)[:2])       # keep the first two sentences

@torch.no_grad()
def embed(sents):
    b = btok(sents, padding=True, truncation=True, max_length=128, return_tensors='pt').to(DEVICE)
    h = bert(**b).last_hidden_state; m = b['attention_mask'].unsqueeze(-1).float()
    e = ((h * m).sum(1) / m.sum(1)).cpu().numpy()                  # attention-mask mean pooling
    return e / np.linalg.norm(e, axis=1, keepdims=True)

def run(user_prompt, guidance=7.5, steps=25):
    refined = refine(user_prompt)
    img = sd(refined[:300], guidance_scale=float(guidance), num_inference_steps=int(steps),
             generator=torch.Generator(DEVICE).manual_seed(SEED)).images[0]
    x = np.asarray(img.convert('RGB').resize((RES, RES), Image.LANCZOS), dtype='float32')[None] / 127.5 - 1
    p = tf.nn.softmax(cnn.predict(x, verbose=0)).numpy()[0]
    e = embed([user_prompt, refined])
    return img, refined, {c: float(v) for c, v in zip(CLASSES, p)}, round(float(e[0] @ e[1]), 3)

demo = gr.Interface(
    fn=run, api_name='predict', title='Marine Species Awareness Assistant',
    description='Synthetic images for education only. They are not real specimens or evidence.',
    inputs=[gr.Textbox(label='Your prompt', value='A detailed studio photograph of a European sea bass, side view, plain background'),
            gr.Slider(1, 12, 7.5, label='Guidance scale'), gr.Slider(10, 50, 25, step=5, label='Steps')],
    outputs=[gr.Image(label='Stable Diffusion image'), gr.Textbox(label='Prompt refined by GPT-2'),
             gr.Label(num_top_classes=3, label='CNN predicted species'), gr.Number(label='BERT similarity (prompt vs refined)')])

if __name__ == '__main__':
    demo.launch(share=True)
