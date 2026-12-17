import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"

os.environ.setdefault("HF_HOME", str(CACHE / "hf"))
os.environ.setdefault("TORCH_HOME", str(CACHE / "torch"))
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")


@dataclass(frozen=True)
class Config:
    DATA_DIR: Path = Path(os.environ.get(
        "NUTRITION_DATA_DIR",
        ROOT / "data" if (ROOT / "data").is_dir() else Path.home() / "Downloads" / "data",
    ))
    SAVE_PATH: Path = ROOT / "artifacts" / "calorie_model.pt"
    TEXT_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    IMAGE_MODEL: str = "resnet50.a1_in1k"
    TEXT_UNFREEZE: tuple[str, ...] = ("encoder.layer.5.",)
    IMAGE_UNFREEZE: tuple[str, ...] = ("layer3.", "layer4.")
    IMAGE_SIZE: int = 224
    MAX_LENGTH: int = 128
    HIDDEN_DIM: int = 128
    DROPOUT: float = 0.15
    VAL_SIZE: float = 0.15
    SEED: int = 42
    BATCH_SIZE: int = 4
    ACCUM_STEPS: int = 4
    EPOCHS: int = 16
    LR_SCHEDULE_EPOCHS: int = 20
    STOP_VAL_MAE: float = 35.0
    TARGET_TEST_MAE: float = 50.0
    PATIENCE: int = 6
    TEXT_LR: float = 3e-5
    IMAGE_LR: float = 2e-4
    CLASSIFIER_LR: float = 1e-3
    CALORIE_SCALE: float = 250.0
    DEVICE: str = "auto"
    MAX_TRAIN_MINUTES: float = 25.0
    REFINE_EPOCHS: int = 6
    INIT_PATH: Path | None = None
    EMA_DECAY: float = 0.0
    VAL_FLIP: bool = True
