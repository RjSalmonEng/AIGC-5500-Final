"""Piece 5: distillation into a small student, quantization, and cost measured on this laptop."""
import torch.nn.functional as F

DISTILL_TEMPERATURE = 4.0
DISTILL_ALPHA = 0.7          # weight of the soft-target term; neither value is tuned


def distillation_loss(student_logits, teacher_logits, labels, temperature=DISTILL_TEMPERATURE, alpha=DISTILL_ALPHA):
    """alpha * T^2 * KL(softmax(teacher / T) || softmax(student / T)) + (1 - alpha) * cross-entropy(student, labels).
    The T^2 keeps the soft-target gradients on the same scale as the hard-label ones (Hinton et al., 2015)."""
    soft = F.kl_div(F.log_softmax(student_logits / temperature, dim=1), F.softmax(teacher_logits / temperature, dim=1),
                    reduction="batchmean")
    return alpha * temperature ** 2 * soft + (1 - alpha) * F.cross_entropy(student_logits, labels)


# ---- Quantization at three settings ----

import copy
import hashlib
import io
import os
import platform

import torch
import torch.nn as nn

QUANTIZATION_SETTINGS = ("dynamic_int8", "static_int8_per_tensor", "static_int8_per_channel")
CALIBRATION_IMAGES = 512


class WithInputTransform(nn.Module):
    """A model with its input transform inside, so a timed call includes the resize and normalisation the client
    pays for (ResNet-18). transform=None for the 28 by 28 models."""

    def __init__(self, model, transform=None):
        super().__init__()
        self.model, self.transform = model, transform

    def forward(self, images):
        return self.model(self.transform(images) if self.transform is not None else images)


def quantize(model, setting, calibration_images):
    """Returns a quantized copy of a float model (eval mode). Calibration images come from holdout, never val."""
    from torch.ao.quantization import QConfig, QConfigMapping, MinMaxObserver, get_default_qconfig, \
        get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
    torch.backends.quantized.engine = "x86"
    model = copy.deepcopy(model).eval()
    if setting == "dynamic_int8":
        return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
    if setting == "static_int8_per_tensor":
        qconfig = QConfig(activation=get_default_qconfig("x86").activation,
                          weight=MinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_tensor_symmetric))
        mapping = QConfigMapping().set_global(qconfig)
    elif setting == "static_int8_per_channel":
        mapping = get_default_qconfig_mapping("x86")
    else:
        raise ValueError(setting)
    prepared = prepare_fx(model, mapping, example_inputs=(calibration_images[:1],))
    with torch.no_grad():
        for start in range(0, len(calibration_images), 128):
            prepared(calibration_images[start:start + 128])
    return convert_fx(prepared)


def quantized_module_types(model):
    """The module types in a converted model, to show the table measures quantized kernels."""
    return sorted({type(module).__module__ + "." + type(module).__name__ for module in model.modules()
                   if "quantized" in type(module).__module__})


# ---- Cost, measured on this laptop ----

def state_dict_sha256(model):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def saved_size_mb(model, path):
    torch.save(model.state_dict(), path)
    size = os.path.getsize(path) / 1e6
    os.remove(path)
    return size


def hardware_string():
    import subprocess
    try:
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"]).decode().strip()
    except Exception:
        cpu = platform.processor()
    return f"{cpu}; {platform.platform()}; Python {platform.python_version()}; torch {torch.__version__}"


def peak_memory_mb_any(model, input_shape, path):
    """The starter's peak_memory_mb (fresh process, torch.save of the whole model). A model converted with FX
    quantization cannot be unpickled in torch 2.2 (and the starter's script then never exits, because its sampling
    thread keeps running), so for those the fresh process loads a TorchScript trace of the same model instead
    (torch.jit.load), with the same sampling of resident memory in a daemon thread. Returns (MB, method)."""
    import subprocess
    import sys
    from .utils import peak_memory_mb, _PEAK_SCRIPT
    if not any(isinstance(module, torch.fx.GraphModule) for module in model.modules()):
        return peak_memory_mb(model, input_shape, path=path), "torch.save"
    with torch.no_grad():
        traced = torch.jit.trace(model.eval(), torch.rand(*input_shape))
    torch.jit.save(traced, path)
    script = (_PEAK_SCRIPT.replace("torch.load(sys.argv[1], weights_only=False)", "torch.jit.load(sys.argv[1])")
              .replace("threading.Thread(target=sample)", "threading.Thread(target=sample, daemon=True)"))
    try:
        out = subprocess.check_output([sys.executable, "-c", script, path, ",".join(str(v) for v in input_shape)],
                                      timeout=120)
    finally:
        if os.path.exists(path):
            os.remove(path)
    return float(out.decode().strip()), "torch.jit.trace"
