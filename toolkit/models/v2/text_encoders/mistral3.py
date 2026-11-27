from transformers import Mistral3ForConditionalGeneration, Mistral3Model

from .._mixin import OstrisTransformersMixin


class Mistral3TextEncoder(Mistral3ForConditionalGeneration, OstrisTransformersMixin):
    """Mistral3 conditioning stack (flux2)."""

    aitk_subfolder = "text_encoder"
    aitk_tokenizer_subfolder = "tokenizer"

    # comfy repacks of the flux2 TE; fp8/bf16 variants, local file always wins
    aitk_comfy_repo = "Comfy-Org/Flux-2-Dev"
    aitk_config_repo = "mistralai/Mistral-Small-3.1-24B-Instruct-2503"
    aitk_comfy_weight_names = {
        "mistralai/Mistral-Small-3.1-24B-Instruct-2503": [
            "split_files/text_encoders/mistral_3_small_flux2_fp8.safetensors",
            "split_files/text_encoders/mistral_3_small_flux2_fp4_mixed.safetensors",
            "split_files/text_encoders/mistral_3_small_flux2_bf16.safetensors",
        ],
    }

    # comfy flux2 TE files are the bare language tower in ForCausalLM-ish
    # layout (model.layers.*), plus a tekken tokenizer blob; the vision
    # stack and lm_head are not shipped and flux2 never runs them.
    _DROPPED_KEYS = ("tekken_model",)
    _BACKBONE_PREFIXES = ("language_model.", "vision_tower.", "multi_modal_projector.")

    @classmethod
    def get_transformer_block_names(cls):
        return ["model.language_model.layers", "language_model.model.layers"]

    @classmethod
    def aitk_config_from_state_dict(cls, state_dict):
        # comfy flux2 TE files are pruned Mistral: 30 of the repo's 40
        # layers (flux2 only reads hidden states 10/20/30). Sniff the real
        # depth so the built model matches the checkpoint.
        import re

        depth = [
            int(m.group(1))
            for k in state_dict
            if (m := re.match(r"model\.language_model\.layers\.(\d+)\.", k))
        ]
        if not depth:
            return None
        config = cls._load_single_file_config(cls.aitk_config_repo, None)
        text_config = getattr(config, "text_config", config)
        text_config.num_hidden_layers = max(depth) + 1
        return config

    @classmethod
    def convert_state_dict_on_load(cls, state_dict):
        out = {}
        for key, value in state_dict.items():
            if key in cls._DROPPED_KEYS:
                continue
            if key.startswith("model.") and not key[
                len("model.") :
            ].startswith(cls._BACKBONE_PREFIXES):
                key = "model.language_model." + key[len("model.") :]
            out[key] = value
        return out

    @classmethod
    def aitk_from_config(cls, config):
        model = super().aitk_from_config(config)
        # single-file (comfy) loads carry no weights for these; drop the
        # modules so the state dict covers the whole model. The vision
        # stack lives on the backbone (model.model), lm_head on the root.
        for owner in (model, getattr(model, "model", None)):
            if owner is None:
                continue
            for attr in ("vision_tower", "multi_modal_projector", "lm_head"):
                if hasattr(owner, attr):
                    delattr(owner, attr)
        # this transformers version computes logits unconditionally in
        # ForConditionalGeneration.forward(); with lm_head deleted the
        # hidden-state extraction dies with AttributeError. Pruned TE files
        # ship no lm_head weights, so stub it with zero-cost Identity — the
        # "logits" are computed and discarded.
        import torch

        if not hasattr(model, "lm_head"):
            model.lm_head = torch.nn.Identity()
        # the pruned TE files omit the final norm weight (flux2 reads
        # pre-norm hidden states 10/20/30); materialize it as identity so
        # the load covers every parameter
        lm = getattr(getattr(model, "model", None), "language_model", None)
        if lm is not None and getattr(lm, "norm", None) is not None:
            import torch

            dim = lm.norm.weight.shape[0]
            lm.norm.weight = torch.nn.Parameter(
                torch.ones(dim, dtype=torch.bfloat16), requires_grad=False
            )
        return model


class Mistral3ModelEncoder(Mistral3Model, OstrisTransformersMixin):
    """The inner Mistral3 base model (ernie_image's text encoder)."""

    aitk_subfolder = "text_encoder"
    aitk_tokenizer_subfolder = "tokenizer"

    @classmethod
    def get_transformer_block_names(cls):
        return ["language_model.layers"]
