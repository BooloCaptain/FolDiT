"""Selectable frozen protein-language-model embedding backends.

An embedder wraps a pretrained sequence model and exposes two things to the
rest of FolDiT:

* a static :class:`EmbedderSpec` (identity, embedding width, representation
  layer) used to name/validate the on-disk embedding cache, and
* ``embed_batch(seqs) -> list[Tensor[L, embed_dim]]`` for cache extraction.

Training, evaluation, and data loading never touch these backends; they only
read precomputed rows from the cache. Adding a new embedder therefore means
adding a registry entry plus a small adapter class here.

Weight checkpoints follow the standard environment conventions:
``TORCH_HOME`` controls the fair-esm ESM-2 checkpoint (``$TORCH_HOME/hub``),
and ``HF_HOME`` controls the Hugging Face cache used by the ESMC backend.
"""

from __future__ import annotations

import gc
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List

if TYPE_CHECKING:
    import torch

ESM2_3B_NAME = "esm2_t36_3B_UR50D"
ESM2_3B_EMBED_DIM = 2560
ESM2_3B_REPR_LAYER = 36
ESM2_3B_URL = (
    "https://dl.fbaipublicfiles.com/fair-esm/models/"
    f"{ESM2_3B_NAME}.pt"
)

DEFAULT_EMBEDDER = "esm2_3b"
DEFAULT_EMBED_DIM = ESM2_3B_EMBED_DIM


@dataclass(frozen=True)
class EmbedderSpec:
    """Static description of a selectable sequence embedder."""

    name: str
    model_id: str
    embed_dim: int
    repr_layer: int
    backend: str
    description: str = ""


EMBEDDER_SPECS: Dict[str, EmbedderSpec] = {
    "esm2_3b": EmbedderSpec(
        name="esm2_3b",
        model_id=ESM2_3B_NAME,
        embed_dim=ESM2_3B_EMBED_DIM,
        repr_layer=ESM2_3B_REPR_LAYER,
        backend="esm2",
        description="ESM-2 3B UR50D (fair-esm, layer 36)",
    ),
    "esmc_300m": EmbedderSpec(
        name="esmc_300m",
        model_id="biohub/ESMC-300M-hf",
        embed_dim=960,
        repr_layer=30,
        backend="esmc",
        description="ESM-C 300M (Hugging Face transformers, final layer)",
    ),
    "esmc_600m": EmbedderSpec(
        name="esmc_600m",
        model_id="biohub/ESMC-600M-hf",
        embed_dim=1152,
        repr_layer=36,
        backend="esmc",
        description="ESM-C 600M (Hugging Face transformers, final layer)",
    ),
    "esmc_6b": EmbedderSpec(
        name="esmc_6b",
        model_id="biohub/ESMC-6B-hf",
        embed_dim=2560,
        repr_layer=80,
        backend="esmc",
        description="ESM-C 6B (Hugging Face transformers, final layer)",
    ),
}


def validate_embedder_name(name: str) -> str:
    if name not in EMBEDDER_SPECS:
        raise ValueError(
            f"Unknown cache.embedder '{name}'. "
            f"Available embedders: {sorted(EMBEDDER_SPECS)}")
    return name


def resolve_embedder_spec(cfg) -> EmbedderSpec:
    """Return the :class:`EmbedderSpec` selected by ``cfg.cache.embedder``."""
    name = getattr(cfg.cache, "embedder", DEFAULT_EMBEDDER)
    return EMBEDDER_SPECS[validate_embedder_name(name)]


def _esm2_3b_checkpoint_path(model_id: str = ESM2_3B_NAME) -> Path:
    import torch

    ckpt_dir = Path(torch.hub.get_dir()) / "checkpoints"
    path = ckpt_dir / f"{model_id}.pt"
    if not path.exists():
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        print(f"[EMBED] downloading ESM-2 3B weights -> {path}")
        torch.hub.download_url_to_file(ESM2_3B_URL, str(path),
                                       progress=False)
    return path


def _materialize_meta_tensors(module: torch.nn.Module) -> None:
    """Replace leftover meta parameters/buffers (unused contact head)
    with real zero tensors so the model can move to the target device.
    """
    import torch

    for sub in module.modules():
        for name, p in list(sub._parameters.items()):
            if p is not None and p.is_meta:
                sub._parameters[name] = torch.nn.Parameter(
                    torch.zeros(p.shape, dtype=torch.float32),
                    requires_grad=False)
        for name, b in list(sub._buffers.items()):
            if b is not None and b.is_meta:
                sub._buffers[name] = torch.zeros(b.shape,
                                                 dtype=torch.float32)


def load_esm2_3b(device: torch.device, model_id: str = ESM2_3B_NAME):
    """Load ESM-2 3B directly into bf16 without an fp32 CPU model.

    The default fair-esm path builds the model in fp32 on CPU (~12 GiB) and
    then loads a ~5.3 GiB fp16 checkpoint on top, which OOMs a 16-23 GiB
    WSL VM. Instead, build the model on the meta device, assign the mmap'd
    checkpoint tensors, and convert straight to bf16 on ``device``.
    """
    import torch
    from esm.data import Alphabet
    from esm.model.esm2 import ESM2

    ckpt_path = _esm2_3b_checkpoint_path(model_id)
    try:
        model_data = torch.load(ckpt_path, map_location="cpu", mmap=True,
                                weights_only=False)
    except RuntimeError:
        model_data = torch.load(ckpt_path, map_location="cpu",
                                weights_only=False)
    cfg = model_data["cfg"]["model"]
    prefix = re.compile(r"^encoder\.sentence_encoder\.|^encoder\.")
    state = {prefix.sub("", k): v for k, v in model_data["model"].items()}
    alphabet = Alphabet.from_architecture("ESM-1b")
    with torch.device("meta"):
        model = ESM2(
            num_layers=cfg.encoder_layers,
            embed_dim=cfg.encoder_embed_dim,
            attention_heads=cfg.encoder_attention_heads,
            alphabet=alphabet,
            token_dropout=cfg.token_dropout,
        )
    allowed_missing = {
        "contact_head.regression.weight",
        "contact_head.regression.bias",
    }
    expected = set(model.state_dict().keys())
    found = set(state.keys())
    unexpected = found - expected
    missing = expected - found - allowed_missing
    if unexpected or missing:
        raise RuntimeError(
            f"Unexpected ESM-2 state_dict keys: missing={sorted(missing)[:5]} "
            f"unexpected={sorted(unexpected)[:5]}")
    model.load_state_dict(state, strict=False, assign=True)
    del model_data, state
    gc.collect()
    _materialize_meta_tensors(model)
    model = model.eval().to(device=device, dtype=torch.bfloat16)
    for p in model.parameters():
        p.requires_grad_(False)
    gc.collect()
    return model, alphabet


class ProteinEmbedder:
    """Adapter interface used by cache extraction."""

    def __init__(self, spec: EmbedderSpec, device: torch.device):
        self.spec = spec
        self.device = device

    @property
    def embed_dim(self) -> int:
        return int(self.spec.embed_dim)

    def embed_batch(self, seqs: List[str]) -> List[torch.Tensor]:
        raise NotImplementedError


class ESM2Embedder(ProteinEmbedder):
    """fair-esm ESM-2 backend (ESM2 checkpoint)."""

    def __init__(self, spec: EmbedderSpec, device: torch.device):
        super().__init__(spec, device)
        self.model, self.alphabet = load_esm2_3b(device, spec.model_id)
        self.model.eval()

    def embed_batch(self, seqs: List[str]) -> List[torch.Tensor]:
        import torch

        with torch.inference_mode():
            bc = self.model.alphabet.get_batch_converter()
            _, _, tokens = bc([("p", s) for s in seqs])
            tokens = tokens.to(self.device)
            with torch.autocast(device_type=self.device.type,
                                dtype=torch.bfloat16,
                                enabled=self.device.type == "cuda"):
                out = self.model(tokens,
                                 repr_layers=[self.spec.repr_layer],
                                 return_contacts=False)
            reps = out["representations"][self.spec.repr_layer].float()
        return [reps[b, 1: 1 + len(s)] for b, s in enumerate(seqs)]


class ESMCEmbedder(ProteinEmbedder):
    """ESM-C backend using Hugging Face transformers' native ESMC model."""

    def __init__(self, spec: EmbedderSpec, device: torch.device):
        super().__init__(spec, device)
        try:
            import torch
            from transformers import EsmcModel, EsmcTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "ESM-C embedders require transformers>=5.16.0. "
                "Install it with `pip install 'transformers>=5.16.0'`."
            ) from exc
        self.model = EsmcModel.from_pretrained(spec.model_id,
                                               dtype=torch.bfloat16)
        self.model = self.model.eval().to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.tokenizer = EsmcTokenizer()

    def embed_batch(self, seqs: List[str]) -> List[torch.Tensor]:
        import torch

        with torch.inference_mode():
            encoded = self.tokenizer(list(seqs), return_tensors="pt",
                                     padding=True)
            encoded = {
                k: v.to(self.device)
                for k, v in encoded.items() if torch.is_tensor(v)
            }
            with torch.autocast(device_type=self.device.type,
                                dtype=torch.bfloat16,
                                enabled=self.device.type == "cuda"):
                out = self.model(**encoded)
            reps = out.last_hidden_state.float()
        # EsmcTokenizer wraps every sequence in <cls> ... <eos> and right-pads;
        # each residue is a single character-level token.
        return [reps[b, 1: 1 + len(s)] for b, s in enumerate(seqs)]


def build_embedder(spec: EmbedderSpec, device: torch.device) -> ProteinEmbedder:
    if spec.backend == "esm2":
        return ESM2Embedder(spec, device)
    if spec.backend == "esmc":
        return ESMCEmbedder(spec, device)
    raise ValueError(f"Unknown embedder backend '{spec.backend}'")


def load_embedder(cfg, device: torch.device) -> ProteinEmbedder:
    """Instantiate and load the embedder selected by ``cfg.cache.embedder``."""
    spec = resolve_embedder_spec(cfg)
    print(f"[EMBED] loading {spec.name} ({spec.model_id}) on {device} ...")
    return build_embedder(spec, device)
