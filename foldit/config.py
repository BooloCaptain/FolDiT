"""Typed YAML configuration. Unknown keys are rejected."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

# Default config used by CLI entry points when --config is omitted.
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "baseline.yaml"


@dataclass
class DataConfig:
    dataset_dir: str = "data/proteinflow_20230102_stable"
    train_split: str = "train"
    val_split: str = "valid"
    eval_split: str = ""
    min_len: int = 30
    max_len: int = 128
    monomers_only: bool = True
    max_missing_frac: float = 0.10
    min_bond_len: float = 2.0
    max_bond_len: float = 4.5
    coord_scale: float = 10.0
    pad_multiple: int = 32
    num_workers: int = 2
    pin_memory: bool = True
    crop_len: Optional[int] = None
    cluster_balanced: bool = False
    val_monomers_only: Optional[bool] = None
    val_max_len: Optional[int] = None
    val_crop_len: Optional[int] = None
    parsed_dir: str = "data/parsed"
    # prepare_data defaults. ``store_max_len=None`` means use ``max_len``.
    store_max_len: Optional[int] = None
    prepare_splits: List[str] = field(default_factory=list)
    prepare_workers: int = 8
    val_max_proteins: int = 32
    pad_to_max_len: bool = False


@dataclass
class CacheConfig:
    enabled: bool = True
    dir: str = "data/esm2_3b_cache"
    # Selectable sequence embedder: "esm2_3b" (default), "esmc_300m",
    # "esmc_600m", or "esmc_6b". See foldit/embedders.py.
    embedder: str = "esm2_3b"
    min_free_gb: float = 8.0
    # Release memmap pages after each read. Without this the guest page cache
    # grows to the size of the cache file (77 GB here), which WSL does not
    # return to the host and eventually OOMs the VM.
    drop_pages: bool = True

    def __post_init__(self) -> None:
        from .embedders import validate_embedder_name
        validate_embedder_name(self.embedder)


@dataclass
class ModelConfig:
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 12
    ffn_mult: float = 2.667
    dropout: float = 0.0
    rope_base: float = 10000.0
    n_freqs: int = 16
    use_pair_bias: bool = False
    rbf_bins: int = 20
    rbf_max_dist: float = 30.0
    rel_sep_clamp: int = 32
    pair_hidden: int = 64
    use_qk_norm: bool = False
    use_chiral_pair_bias: bool = True
    use_chiral_1d: bool = True
    esm_dropout: float = 0.0
    # SimpleFold2 encoder-decoder split (0 = unified trunk).
    n_enc_layers: int = 0
    n_dec_layers: int = 0


@dataclass
class FlowConfig:
    t_dist: str = "logit_normal"
    t_unif_mix: float = 0.02
    t_logit_mu: float = 0.8
    t_logit_sigma: float = 1.7
    t_beta_a: float = 1.9
    t_beta_b: float = 1.0
    t_eps: float = 1e-4
    use_rigid_align: bool = False
    lambda_lddt: float = 1.0
    lddt_schedule: str = "simplefold_finetune"
    lambda_chiral: float = 2.0
    chiral_schedule: str = "t"
    lddt_cutoff: float = 15.0
    lddt_thresholds: List[float] = field(
        default_factory=lambda: [0.5, 1.0, 2.0, 4.0])
    sampler: str = "sde"
    sample_steps: int = 200
    tau: float = 0.01
    sde_eta: float = 0.05
    sde_w_scale: float = 1.0
    val_sample_steps: int = 100
    eval_sample_steps: int = 200
    # AF3 variance-exploding EDM sampler (sampler: af3).
    af3_s_max: float = 160.0
    af3_s_min: float = 4e-4
    af3_rho: float = 7.0
    af3_gamma_0: float = 0.8
    af3_gamma_min: float = 1.0
    af3_noise_scale: float = 1.003
    af3_step_scale: float = 1.5
    af3_final_eta_one: bool = True
    # SimpleFold2 velocity-MSE time weighting.
    vel_time_weight: bool = False


@dataclass
class TrainConfig:
    seed: int = 42
    total_steps: int = 100000
    warmup_steps: int = 1000
    lr: float = 1e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    min_lr_ratio: float = 0.05
    batch_size: int = 8
    num_copies: int = 8
    amp: bool = True
    log_interval: int = 10
    val_interval: int = 500
    checkpoint_interval: int = 500
    keep_checkpoints: int = 0
    best_metric: str = "val_tm"
    output_dir: str = "runs/baseline"
    resume: bool = False
    compile: bool = False
    optimizer: str = "adamw"
    muon_lr: float = 4e-4


@dataclass
class EvalConfig:
    checkpoint_path: str = ""
    split: str = ""
    num_samples: int = 5
    sampler: str = ""
    tau: float = -1.0
    output_dir: str = ""
    max_proteins: Optional[int] = None
    visualize_proteins: int = 5
    save_samples: bool = False
    # Empty = use evaluation.output_dir, else the newest eval_*/samples.npz
    # under training.output_dir.
    samples_path: str = ""


@dataclass
class Config:
    device: str = "cuda"
    data: DataConfig = field(default_factory=DataConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)

    def __post_init__(self) -> None:
        if self.flow.t_dist not in ("logit_normal", "beta"):
            raise ValueError("flow.t_dist must be 'logit_normal' or 'beta'")
        if self.flow.lddt_schedule not in (
                "constant", "simplefold_finetune", "t_squared"):
            raise ValueError("invalid flow.lddt_schedule")
        if self.flow.chiral_schedule not in ("t", "constant", "t_squared"):
            raise ValueError("invalid flow.chiral_schedule")
        if self.flow.sampler not in ("sde", "ode", "af3"):
            raise ValueError("flow.sampler must be 'sde', 'ode' or 'af3'")
        if self.training.best_metric != "val_tm":
            raise ValueError("training.best_metric must be 'val_tm'")
        if self.training.optimizer not in ("adamw", "muon_adamw"):
            raise ValueError(
                "training.optimizer must be 'adamw' or 'muon_adamw'")
        if self.model.n_enc_layers > 0 and self.model.n_dec_layers <= 0:
            raise ValueError(
                "model.n_dec_layers must be > 0 when n_enc_layers > 0")


def resolve_split_filters(cfg: Config, split: str) -> Dict[str, Any]:
    """Effective dataset filters for ``split`` (shared by data + cache)."""
    d = cfg.data
    max_len = int(d.max_len)
    monomers_only = bool(d.monomers_only)
    if split == d.val_split:
        if d.val_monomers_only is not None:
            monomers_only = bool(d.val_monomers_only)
        if d.val_max_len is not None:
            max_len = int(d.val_max_len)
    return {"monomers_only": monomers_only,
            "min_len": int(d.min_len),
            "max_len": max_len,
            "max_missing_frac": float(d.max_missing_frac)}


_SECTION_TYPES = {
    "data": DataConfig,
    "cache": CacheConfig,
    "model": ModelConfig,
    "flow": FlowConfig,
    "training": TrainConfig,
    "evaluation": EvalConfig,
}


def _build_section(cls: type, raw: Dict[str, Any], name: str) -> Any:
    valid = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - valid
    if unknown:
        raise ValueError(
            f"Unknown config key(s) in section '{name}': {sorted(unknown)}")
    return cls(**raw)


def load_config(path: Union[str, Path]) -> Config:
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Config {path} must map onto sections.")
    cfg = Config()
    for name, section in raw.items():
        if name == "device":
            cfg.device = str(section)
            continue
        if name not in _SECTION_TYPES:
            raise ValueError(
                f"Unknown config section '{name}': {sorted(_SECTION_TYPES)}")
        setattr(cfg, name, _build_section(_SECTION_TYPES[name], section, name))
    if cfg.training.compile and "pad_to_max_len" not in raw.get("data", {}):
        cfg.data.pad_to_max_len = True
    return cfg


def save_config(cfg: Config, path: Union[str, Path]) -> None:
    with open(path, "w") as fh:
        yaml.safe_dump(dataclasses.asdict(cfg), fh, sort_keys=False)
