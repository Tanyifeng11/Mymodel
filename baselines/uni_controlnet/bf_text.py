"""The original SD1.5 last-layer CLIP text encoder, loaded fully offline."""
import torch
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer


class FrozenText(torch.nn.Module):
    def __init__(self, tokenizer, config):
        super().__init__()
        self.tokenizer = CLIPTokenizer.from_pretrained(tokenizer, local_files_only=True)
        text_config = CLIPTextConfig.from_pretrained(config, local_files_only=True)
        if (text_config.hidden_size, text_config.num_hidden_layers) != (768, 12):
            raise ValueError("Expected the SD1.5 CLIP ViT-L/14 text encoder.")
        # The full weights are supplied by the SHA-pinned official Uni release.
        self.transformer = CLIPTextModel(text_config).eval().requires_grad_(False)

    def forward(self, text):
        ids = self.tokenizer(text, padding="max_length", max_length=77, truncation=True,
                             return_tensors="pt").input_ids.to(self.transformer.device)
        return self.transformer(input_ids=ids).last_hidden_state

    def encode(self, text):
        return self(text)
