from dataclasses import dataclass, field


@dataclass
class PreprocessConfig:
    min_gene_fraction: float = 0.025
    library_size: float = 10000.0
    clip: float = 10.0
    pca_components: int = 50
    allow_missing_genes: bool = False


@dataclass
class GraphConfig:
    spatial_k: int = 6
    rna_k: int = 10
    protein_k: int = 10


@dataclass
class ModelConfig:
    widths: list[int] = field(default_factory=lambda: [512, 256, 256])
    heads: int = 4
    feature_gate_heads: int = 4
    feature_gate_width: int = 64
    scorer_width: int = 64
    decoder_width: int = 256
    protein_branch_width: int = 64
    dropout: float = 0.2
    attention_dropout: float = 0.1


@dataclass
class TrainConfig:
    epochs: int = 60
    learning_rate: float = 0.0002
    weight_decay: float = 0.0001
    grad_clip: float = 1.0
    align_warmup: int = 20
    lambda_rna: float = 1.0
    lambda_protein: float = 1.0
    lambda_prediction: float = 5.0
    lambda_cross: float = 0.1
    lambda_alignment: float = 0.1


@dataclass
class Config:
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
