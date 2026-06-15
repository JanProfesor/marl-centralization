from .dtde import DTDETrainer
from .ctde import CTDETrainer
from .ctce import CTCETrainer

TRAINERS = {
    "dtde": DTDETrainer,
    "ctde": CTDETrainer,
    "ctce": CTCETrainer,
}

__all__ = ["DTDETrainer", "CTDETrainer", "CTCETrainer", "TRAINERS"]
