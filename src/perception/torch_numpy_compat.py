"""Work around torch built against NumPy 1.20 while the runtime uses NumPy 1.26+."""

import numpy as np

_patched = False


def normalize_numpy_value(data):
    if isinstance(data, np.ndarray):
        return np.array(data, copy=True)
    if isinstance(data, np.generic):
        return data.item()
    return data


def normalize_index(idx):
    if isinstance(idx, np.ndarray):
        return idx.tolist()
    if isinstance(idx, np.generic):
        return idx.item()
    if isinstance(idx, tuple):
        return tuple(normalize_index(i) for i in idx)
    if isinstance(idx, list):
        return [normalize_index(i) for i in idx]
    return idx


def patch_torch_numpy_compat() -> None:
    global _patched
    if _patched:
        return

    import torch

    _from_numpy = torch.from_numpy

    def _from_numpy_safe(arr):
        arr = normalize_numpy_value(arr)
        try:
            return _from_numpy(arr)
        except (TypeError, RuntimeError):
            return torch.as_tensor(np.ascontiguousarray(arr).copy())

    torch.from_numpy = _from_numpy_safe

    _tensor_numpy = torch.Tensor.numpy

    def _tensor_numpy_safe(self, *args, **kwargs):
        try:
            arr = _tensor_numpy(self, *args, **kwargs)
        except (TypeError, RuntimeError):
            return np.array(self.detach().cpu().tolist())
        return np.array(arr, copy=True)

    torch.Tensor.numpy = _tensor_numpy_safe

    _tensor_getitem = torch.Tensor.__getitem__

    def _tensor_getitem_safe(self, idx):
        return _tensor_getitem(self, normalize_index(idx))

    torch.Tensor.__getitem__ = _tensor_getitem_safe
    _patched = True
