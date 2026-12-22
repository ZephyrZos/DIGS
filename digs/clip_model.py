"""OpenCLIP ViT-B/16 (LAION-2B) image and text encoder."""

import os
from typing import List

import torch
from torch import Tensor

MODEL_NAME = "ViT-B-16"
PRETRAINED_TAG = "laion2b_s34b_b88k"
PROMPT_TEMPLATE = "an image of {}"


class CLIPModel:
    """Thin wrapper around open_clip in fp16.

    The weights are taken from ``$DIGS_CLIP_CKPT`` (or ``ckpts/clip_laion2b/
    open_clip_pytorch_model.bin`` when present) and otherwise downloaded by
    open_clip.
    """

    embed_dim = 512
    prompt_template = PROMPT_TEMPLATE

    def __init__(self, device: str = "cuda"):
        import open_clip
        pretrained = os.environ.get("DIGS_CLIP_CKPT")
        if pretrained is None:
            local = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 "ckpts", "clip_laion2b", "open_clip_pytorch_model.bin")
            pretrained = local if os.path.exists(local) else PRETRAINED_TAG
        model, _, preprocess = open_clip.create_model_and_transforms(
            MODEL_NAME, pretrained=pretrained, precision="fp16")
        self.model = model.to(device).eval()
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(MODEL_NAME)
        self.device = device

    @torch.no_grad()
    def embed_images(self, images) -> Tensor:
        """L2-normalised embeddings of a list of PIL images, [B, 512] float32."""
        pixels = torch.stack([self.preprocess(img) for img in images])
        pixels = pixels.to(device=self.device, dtype=torch.float16)
        return self.model.encode_image(pixels, normalize=True).float()

    @torch.no_grad()
    def embed_text(self, prompts: List[str]) -> Tensor:
        """L2-normalised embeddings of a list of strings, [N, 512] float32."""
        tokens = torch.cat([self.tokenizer(p) for p in prompts]).to(self.model.logit_scale.device)
        return self.model.encode_text(tokens, normalize=True).float()

    @torch.no_grad()
    def rescale(self, similarity: Tensor) -> Tensor:
        """Multiply cosine similarities by the learned logit scale."""
        return self.model.logit_scale.exp() * similarity
