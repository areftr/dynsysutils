from pathlib import Path

import numpy as np
import torch
from beartype import beartype

from dynsysutils.controller.by_feature.trainable.trainable import OfflineTrainableController


@beartype
class RlController(OfflineTrainableController):
    def tensors_cpu(self) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def load_tensors(self, blob: dict[str, torch.Tensor]) -> None:
        _ = blob
        raise NotImplementedError

    def save_model(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"tensors": self.tensors_cpu()}, path)

    def load_model(self, path: Path) -> None:
        raw = torch.load(path, map_location="cpu", weights_only=True)
        blob = raw["tensors"] if isinstance(raw, dict) and "tensors" in raw else raw
        self.load_tensors(blob)
    @staticmethod
    def pick_device(use_gpu: bool = False) -> torch.device:
        if use_gpu and torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        if use_gpu and device.type != "cuda":
            print("[rl] cuda unavailable, device=cpu")
        return device

    @staticmethod
    def eval_mlp_numpy(net: torch.nn.Sequential, x: np.ndarray) -> np.ndarray:
        """Evaluate a small Linear+Tanh/ReLU/Sigmoid Sequential MLP in NumPy.

        Avoids PyTorch CPU sgemm BLAS symbol clash with MATLAB in-process ILP64 MKL.
        """
        h = np.asarray(x, dtype=np.float32)
        for layer in net:
            if isinstance(layer, torch.nn.Linear):
                w = layer.weight.detach().cpu().numpy()
                b = layer.bias.detach().cpu().numpy()
                h = h @ w.T + b
            elif isinstance(layer, torch.nn.Tanh):
                h = np.tanh(h)
            elif isinstance(layer, torch.nn.ReLU):
                h = np.maximum(h, np.float32(0.0))
            elif isinstance(layer, torch.nn.Sigmoid):
                h = np.float32(1.0) / (np.float32(1.0) + np.exp(-h))
            else:
                raise TypeError(f"Unsupported layer for NumPy MLP eval: {type(layer)}")
        return h.astype(np.float64)
