
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


class MarineGPT2Generator:

    def __init__(self, model_path):
        self.model_path = model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.tokenizer = GPT2Tokenizer.from_pretrained(model_path)
        self.model = GPT2LMHeadModel.from_pretrained(model_path)

        self.model.to(self.device)
        self.model.eval()

    def generate(
        self,
        prompt,
        max_new_tokens=120,
        temperature=0.8,
        top_k=40
    ):
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.15
            )

        generated_text = self.tokenizer.decode(
            output[0],
            skip_special_tokens=True
        )

        return generated_text
