
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel


class MarineSemanticAnalyzer:

    def __init__(self, model_name="bert-base-uncased"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)

        self.model.to(self.device)
        self.model.eval()

        self.topic_descriptions = {
            "Coral Bleaching": "coral reefs, coral bleaching, ocean warming, reef degradation",
            "Plastic Pollution": "plastic waste, marine debris, microplastics, ocean pollution",
            "Overfishing": "overfishing, fishing pressure, declining fish populations, unsustainable fishing",
            "Marine Biodiversity": "ocean biodiversity, marine species, ecosystem diversity, marine life",
            "Habitat Conservation": "mangroves, seagrass, coral reef habitat, coastal habitat protection",
            "Climate Change": "climate change, sea temperature rise, ocean acidification, sea level rise"
        }

        self.topic_embeddings = self._encode(
            list(self.topic_descriptions.values())
        )

    def _encode(self, texts):
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

            # Mean pooling using the attention mask
            token_embeddings = outputs.last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1)

            summed = (token_embeddings * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1)

            embeddings = summed / counts

            embeddings = F.normalize(embeddings, p=2, dim=1)

        return embeddings

    def analyze(self, text):
        if not text or not text.strip():
            raise ValueError("Please enter a non-empty text.")

        text_embedding = self._encode([text])

        similarities = torch.matmul(
            text_embedding,
            self.topic_embeddings.T
        )[0]

        scores = {
            topic: round(float(score), 4)
            for topic, score in zip(
                self.topic_descriptions.keys(),
                similarities
            )
        }

        ranked_topics = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        return {
            "input_text": text,
            "predicted_topic": ranked_topics[0][0],
            "similarity_score": ranked_topics[0][1],
            "all_scores": scores,
            "ranked_topics": ranked_topics
        }
