from __future__ import annotations

import re

import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.models.absa import AspectSentimentResult


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        print("Using MPS (Apple Silicon GPU)")
        return torch.device("mps")
    print("Using CPU")
    return torch.device("cpu")


class DeBERTaABSA:
    MODEL_ID = "yangheng/deberta-v3-large-absa-v1.1"
    LABEL_MAP = {"Positive": "Positive", "Negative": "Negative", "Neutral": "Neutral"}

    def __init__(self, device: torch.device | None = None, batch_size: int = 16):
        self.device = device or get_device()
        self.batch_size = batch_size

        print(f"Loading model: {self.MODEL_ID}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_ID, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.MODEL_ID)
        self.model.to(self.device)
        self.model.eval()
        print("Model loaded.\n")

    @staticmethod
    def _clean(text: str) -> str:
        text = re.sub(r"\*{1,3}", "", text)
        text = re.sub(r"#{1,6}\s*", "", text)
        text = re.sub(r"`+", "", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def predict_flat_batch(
        self,
        pairs: list[tuple[str, str]],  # [(aspect, sentence), ...]
        show_progress: bool = True,
    ) -> list[AspectSentimentResult]:
        if not pairs:
            return []

        all_probs: list[torch.Tensor] = []
        id2label: dict[int, str] = self.model.config.id2label

        aspects = [p[0] for p in pairs]
        sentences = [p[1] for p in pairs]

        n = len(pairs)
        n_batches = (n + self.batch_size - 1) // self.batch_size
        bar = tqdm(range(n_batches), desc="Batches") if show_progress else range(n_batches)

        for i in bar:
            batch_aspects = aspects[i * self.batch_size : (i + 1) * self.batch_size]
            batch_sentences = sentences[i * self.batch_size : (i + 1) * self.batch_size]

            combined = [f"{s}[SEP]{a}" for s, a in zip(batch_sentences, batch_aspects, strict=False)]
            encoding = self.tokenizer(
                combined,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            )
            encoding = {k: v.to(self.device) for k, v in encoding.items()}

            with torch.no_grad():
                logits = self.model(**encoding).logits

            probs = torch.softmax(logits, dim=-1).cpu()
            all_probs.append(probs)

        all_probs_t = torch.cat(all_probs, dim=0)

        results: list[AspectSentimentResult] = []
        for idx, (raw_aspect, _) in enumerate(pairs):
            p = all_probs_t[idx]
            best_idx = int(p.argmax())
            best_label = self.LABEL_MAP.get(id2label[best_idx], id2label[best_idx])
            raw_scores = {self.LABEL_MAP.get(id2label[j], id2label[j]): p[j].item() for j in range(len(p))}
            results.append(
                AspectSentimentResult(
                    aspect_term=raw_aspect,
                    sentiment=best_label,  # type: ignore[arg-type]
                    confidence=p[best_idx].item(),
                    raw_scores=raw_scores,
                )
            )

        return results
