# Adapted from Lumina-DiMOO for DiMOO-SR inference.
import torch
from .modeling_llada import LLaDAModelLM
from .configuration_llada import LLaDAConfig


class LLaDAForMultiModalGeneration(LLaDAModelLM):
    config_class = LLaDAConfig
    base_model_prefix = "model"

    def __init__(self, config, *args, **kwargs):
        if getattr(config, "use_diffusion_refinement", False):
            raise ValueError(
                "This inference implementation expects a DiMOO-SR checkpoint without diffusion refinement"
            )
        super().__init__(config, *args, **kwargs)

    def forward(self, input_ids=None, infer=True, use_cache=False, **kwargs):
        lengths = [len(example) for example in input_ids]
        max_tokens = max(lengths)
        if torch.is_tensor(input_ids):
            input_ids = input_ids.tolist()
        input_ids = [
            example + [0] * (max_tokens - len(example)) for example in input_ids
        ]
        input_ids = torch.tensor(input_ids, dtype=torch.int64, device=self.device)
        attention_mask = torch.zeros(
            len(lengths), max_tokens, dtype=torch.bool, device=self.device
        )
        for index, length in enumerate(lengths):
            attention_mask[index, :length] = True
        attention_bias = (
            attention_mask[:, :, None] & attention_mask[:, None, :]
        ).unsqueeze(1)
        return super().forward(
            input_ids=input_ids, attention_bias=attention_bias, use_cache=use_cache
        )
