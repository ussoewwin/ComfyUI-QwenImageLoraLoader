
from __future__ import annotations

import inspect
import logging
import os
import re
import sys
import types
from typing import Callable, Optional, Tuple

logger = logging.getLogger(__name__)

_zimage_fast_disk_patched: bool = False
_ZIMAGE_FAST_DISK_TAG = "_qwen_lora_loader_zimage_fast_disk_patch"
_qwen_apply_rotary_emb_compat_applied: bool = False

_ROTARY_SHIM_TAG = "_qwen_lora_loader_rotary_shim"

_NUNCHAKU_QWENIMAGE_APPLY_ROTARY_PATTERNS = (
    re.compile(
        r"from\s+comfy\.ldm\.qwen_image\.model\s+import\s+\([^)]*\bapply_rotary_emb\b",
        re.MULTILINE | re.DOTALL,
    ),
    re.compile(
        r"from\s+comfy\.ldm\.qwen_image\.model\s+import\s+[^\n#]*\bapply_rotary_emb\b",
    ),
)

def _rotary_compat_disabled_by_env() -> bool:
    value = os.environ.get("QWENIMAGE_ROTARY_COMPAT", "").strip().lower()
    return value in ("0", "false", "no", "off", "disable", "disabled")


def _mark_rotary_shim(fn: Callable) -> Callable:
    setattr(fn, _ROTARY_SHIM_TAG, True)
    return fn


def _rotary_shim_installed_on(qwen_image_model) -> bool:
    fn = getattr(qwen_image_model, "apply_rotary_emb", None)
    return fn is not None and getattr(fn, _ROTARY_SHIM_TAG, False)


def _comfyui_has_native_apply_rotary_emb(qwen_image_model) -> bool:
    return (
        getattr(qwen_image_model, "apply_rotary_emb", None) is not None
        and not _rotary_shim_installed_on(qwen_image_model)
    )


def _find_nunchaku_qwenimage_py() -> Optional[str]:
    custom_nodes = os.path.abspath(
        os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)
    )
    for folder in ("ComfyUI-nunchaku", "ComfyUI_Nunchaku", "comfyui-nunchaku"):
        path = os.path.join(custom_nodes, folder, "models", "qwenimage.py")
        if os.path.isfile(path):
            return path
    return None


def _nunchaku_qwenimage_still_imports_apply_rotary_emb() -> Optional[bool]:
    """
    True: nunchaku still imports apply_rotary_emb (compat may be needed).
    False: nunchaku source no longer imports it (skip shim).
    None: qwenimage.py not found (apply only if symbol missing).
    """
    path = _find_nunchaku_qwenimage_py()
    if path is None:
        return None

    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            text = handle.read()
    except OSError as exc:
        logger.debug("Could not read %s for rotary compat probe: %s", path, exc)
        return None

    for pattern in _NUNCHAKU_QWENIMAGE_APPLY_ROTARY_PATTERNS:
        if pattern.search(text):
            return True
    return False


_ROTARY_TARGET_MODULE = "comfy.ldm.qwen_image.model"
_ROTARY_PARENT_MODULE = "comfy.ldm.qwen_image"
_rotary_hook_installed: bool = False


def _install_rotary_alias(qwen_image_model) -> bool:
    """Alias apply_rope1 onto an already imported comfy.ldm.qwen_image.model module."""
    global _qwen_apply_rotary_emb_compat_applied
    if qwen_image_model is None:
        return False
    if _rotary_shim_installed_on(qwen_image_model):
        _qwen_apply_rotary_emb_compat_applied = True
        return True
    if _comfyui_has_native_apply_rotary_emb(qwen_image_model):
        logger.info(
            "apply_rotary_emb compat skipped: ComfyUI already exports apply_rotary_emb"
        )
        return False

    nunchaku_needs = _nunchaku_qwenimage_still_imports_apply_rotary_emb()
    if nunchaku_needs is False:
        logger.info(
            "apply_rotary_emb compat skipped: ComfyUI-nunchaku no longer imports apply_rotary_emb"
        )
        return False

    from comfy.ldm.flux.math import apply_rope1

    qwen_image_model.apply_rotary_emb = _mark_rotary_shim(apply_rope1)
    _qwen_apply_rotary_emb_compat_applied = True
    logger.info(
        "Patched comfy.ldm.qwen_image.model.apply_rotary_emb -> apply_rope1 "
        "(ComfyUI-nunchaku Qwen Image compat)"
    )
    return True


class _RotaryAliasLoader:
    """Loader wrapper that applies the alias right after the target module executes."""

    def __init__(self, loader) -> None:
        self._loader = loader

    def __getattr__(self, item):
        return getattr(self._loader, item)

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        try:
            _install_rotary_alias(module)
        except Exception as exc:
            logger.error("Failed to apply apply_rotary_emb compat patch: %s", exc)


class _RotaryCompatFinder:
    """Resolve comfy.ldm.qwen_image.model through its parent package without importing it.

    Importing comfy here would pull torch during prestartup, which is exactly the state
    ComfyUI warns about. The finder only wraps the loader, so comfy and torch enter
    sys.modules at the moment the model module is actually imported, as usual.
    """

    def find_spec(self, fullname, path=None, target=None):
        if fullname != _ROTARY_TARGET_MODULE or fullname in sys.modules:
            return None
        parent = sys.modules.get(_ROTARY_PARENT_MODULE)
        parent_path = list(getattr(parent, "__path__", None) or [])
        if not parent_path:
            return None
        import importlib.machinery

        spec = importlib.machinery.PathFinder.find_spec(fullname, parent_path)
        if spec is None or spec.loader is None:
            return spec
        spec.loader = _RotaryAliasLoader(spec.loader)
        return spec


def apply_qwen_image_apply_rotary_emb_compat() -> bool:
    """Arm the apply_rotary_emb compat shim without importing comfy or torch.

    ComfyUI >= 0.24 removed comfy.ldm.qwen_image.model.apply_rotary_emb and
    ComfyUI-nunchaku still imports it. The alias is applied by an import hook: at once
    if the module is already imported, otherwise as soon as it is imported - which is
    still before ComfyUI-nunchaku reads the symbol.
    """
    global _qwen_apply_rotary_emb_compat_applied, _rotary_hook_installed
    if _qwen_apply_rotary_emb_compat_applied:
        return True
    if _rotary_compat_disabled_by_env():
        logger.info(
            "apply_rotary_emb compat skipped (QWENIMAGE_ROTARY_COMPAT is disabled)"
        )
        return False

    loaded = sys.modules.get(_ROTARY_TARGET_MODULE)
    if loaded is not None:
        try:
            return _install_rotary_alias(loaded)
        except Exception as e:
            logger.error("Failed to apply apply_rotary_emb compat patch: %s", e)
            return False

    if _rotary_hook_installed:
        return True
    try:
        sys.meta_path.insert(0, _RotaryCompatFinder())
        _rotary_hook_installed = True
        logger.info(
            "apply_rotary_emb compat armed: alias applies when comfy.ldm.qwen_image.model "
            "is imported (torch is not imported during prestartup)"
        )
        return True
    except Exception as e:
        logger.error("Failed to arm apply_rotary_emb compat hook: %s", e)
        return False


def _torch_device_fallback() -> torch.device:
    import torch

    try:
        import comfy.model_management as mm

        return mm.get_torch_device()
    except Exception:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_patched_fuse_to_svdquant_linear(zimage_module: types.ModuleType):
    """Build fuse_to_svdquant_linear with the same lazy-Linear / pop-default fix."""
    from nunchaku.models.linear import SVDQW4A4Linear

    add_comfy_cast_weights_attr = zimage_module.add_comfy_cast_weights_attr

    def fuse_to_svdquant_linear(comfy_linear1: torch.nn.Linear, comfy_linear2: torch.nn.Linear, **kwargs):
        assert comfy_linear1.in_features == comfy_linear2.in_features
        assert comfy_linear1.bias is None and comfy_linear2.bias is None
        if "torch_dtype" in kwargs:
            torch_dtype = kwargs.pop("torch_dtype")
        elif comfy_linear1.weight is not None:
            torch_dtype = comfy_linear1.weight.dtype
        else:
            raise TypeError(
                "fuse_to_svdquant_linear: linear.weight is None; pass torch_dtype= "
                "(ComfyUI lazy Linear before state dict load)."
            )
        if "device" in kwargs:
            device = kwargs.pop("device")
        elif comfy_linear1.weight is not None:
            device = comfy_linear1.weight.device
        else:
            device = _torch_device_fallback()
        svdq_linear = SVDQW4A4Linear(
            comfy_linear1.in_features,
            comfy_linear1.out_features + comfy_linear2.out_features,
            bias=False,
            torch_dtype=torch_dtype,
            device=device,
            **kwargs,
        )
        add_comfy_cast_weights_attr(svdq_linear, comfy_linear1)
        return svdq_linear

    return fuse_to_svdquant_linear


_STUB_MODULE_PREFIXES = ("xformers", "flash_attn")


def _module_name(module):
    """Read ``__name__`` without triggering a module-level ``__getattr__``."""
    try:
        name = object.__getattribute__(module, "__name__")
    except (AttributeError, TypeError):
        return ""
    return name if isinstance(name, str) else ""


def _is_stub_module(module) -> bool:
    """
    True for modules that raise on attribute access instead of returning values.

    Some packs register a failing stub in ``sys.modules`` so that the real
    extension is never imported (for example ``xformers._C_flashattention`` with a
    ``__getattr__`` that raises ``ImportError("_C_flashattention unavailable")``).
    ``hasattr`` / ``getattr`` on such a module propagate that ``ImportError``
    because only ``AttributeError`` is absorbed, which aborted this pack's whole
    patch run. Those modules are never a patch target, so they are skipped.
    """
    return _module_name(module).startswith(_STUB_MODULE_PREFIXES)


def _safe_target_getattr(module, attr):
    """``getattr`` that treats a stub module, or any lookup error, as absent."""
    if module is None or _is_stub_module(module):
        return None
    try:
        return object.__getattribute__(module, attr)
    except (AttributeError, ImportError, TypeError):
        return None


def apply_nunchaku_zimage_fuse_lazy_linear_patch() -> bool:
    """
    Patch ComfyUI-nunchaku ``fuse_to_svdquant_linear`` if that module is already loaded
    (same pop-default and weight-None issues as from_linear).
    """
    for _name, mod in list(sys.modules.items()):
        if mod is None or _is_stub_module(mod):
            continue
        fuse_fn = _safe_target_getattr(mod, "fuse_to_svdquant_linear")
        if fuse_fn is None:
            continue
        if _safe_target_getattr(mod, "ComfyNunchakuZImageAttention") is None:
            continue
        if _safe_target_getattr(mod, "add_comfy_cast_weights_attr") is None:
            continue
        fn = fuse_fn
        if getattr(fn, "_qwen_lora_loader_lazy_linear_patch", False):
            return True
        patched = _make_patched_fuse_to_svdquant_linear(mod)
        patched._qwen_lora_loader_lazy_linear_patch = True
        mod.fuse_to_svdquant_linear = patched
        logger.info("Patched fuse_to_svdquant_linear in %s for ComfyUI lazy Linear.", getattr(mod, "__name__", "?"))
        return True
    return False


def schedule_nunchaku_zimage_fuse_patch_retries() -> None:
    """
    ComfyUI-QwenImageLoraLoader often loads before ComfyUI-nunchaku (folder name order).
    Then ``models.zimage`` is not in sys.modules yet; retry briefly after startup.
    """
    import threading

    def try_once(attempt: int = 0) -> None:
        fuse_ok = apply_nunchaku_zimage_fuse_lazy_linear_patch()
        if fuse_ok:
            apply_nunchaku_zimage_fast_disk_patch()
        if fuse_ok and _zimage_fast_disk_patched:
            return
        if attempt < 24:
            threading.Timer(0.25, lambda: try_once(attempt + 1)).start()

    threading.Timer(0.05, lambda: try_once(0)).start()


def apply_nunchaku_zimage_fast_disk_patch() -> bool:
    """
    Patch ``ZImageModelPatcher.__init__`` to accept the ``fast_disk`` keyword that
    ComfyUI >= 0.38 ``ModelPatcher.clone()`` always passes.

    Upstream nunchaku (development stopped) has::

        def __init__(self, model, load_device, offload_device, size=0, weight_inplace_update=False)

    but v0.38 clone calls ``class_(..., weight_inplace_update=..., fast_disk=...)``,
    so every ``model.clone()`` on a nunchaku Z-Image model (e.g. EasyCache node)
    raises ``TypeError: ZImageModelPatcher.__init__() got an unexpected keyword
    argument 'fast_disk'``. Wrapping the subclass __init__ to swallow/forward the
    kwarg keeps nunchaku untouched and is version-safe: if a future build already
    declares ``fast_disk`` this patch no-ops.
    """
    global _zimage_fast_disk_patched
    if _zimage_fast_disk_patched:
        return True

    # Scan sys.modules ONLY. Never importlib.import_module here: ComfyUI loads
    # packs under names like ``custom_nodes.ComfyUI-nunchaku.model_patcher.zimage``,
    # so importing ``model_patcher.zimage`` would create a *second* module
    # instance and patch a class nobody uses. The retry timer handles the case
    # where this pack's __init__ runs before ComfyUI-nunchaku is imported.
    target_class = None
    for module_name, module in list(sys.modules.items()):
        if module is None or _is_stub_module(module):
            continue
        candidate = _safe_target_getattr(module, "ZImageModelPatcher")
        if isinstance(candidate, type) and (
            "nunchaku" in module_name or module_name.endswith("model_patcher.zimage")
        ):
            target_class = candidate
            logger.info("Found ZImageModelPatcher in %s for fast_disk compat.", module_name)
            break

    if target_class is None:
        return False

    original_init = target_class.__init__
    if getattr(original_init, _ZIMAGE_FAST_DISK_TAG, False):
        _zimage_fast_disk_patched = True
        return True

    try:
        already_supports = "fast_disk" in inspect.signature(original_init).parameters
    except (TypeError, ValueError):
        already_supports = False
    if already_supports:
        _zimage_fast_disk_patched = True
        logger.info("ZImageModelPatcher.__init__ already accepts fast_disk; compat skipped.")
        return True

    def patched_init(self, *args, **kwargs):
        fast_disk = kwargs.pop("fast_disk", None)
        original_init(self, *args, **kwargs)
        # Parent ModelPatcher.__init__ stores fast_disk; set it explicitly so the
        # clone chain (and __del__/pin paths) see a consistent attribute even if
        # the installed ComfyUI parent predates the parameter.
        self.fast_disk = bool(fast_disk) if fast_disk is not None else getattr(self, "fast_disk", False)

    setattr(patched_init, _ZIMAGE_FAST_DISK_TAG, True)
    target_class.__init__ = patched_init
    _zimage_fast_disk_patched = True
    logger.info("Patched ZImageModelPatcher.__init__ for ComfyUI >= 0.38 fast_disk clone kwarg.")
    return True


def apply_nunchaku_patch():
    """
    Apply ComfyUI-nunchaku / Z-Image compatibility patches (Z-Image lazy Linear fix,
    Z-Image fast_disk compat, and apply_rotary_emb compat when needed).
    Returns True if at least one patch was applied or was already active.
    """
    rotary_compat = apply_qwen_image_apply_rotary_emb_compat()
    lazy_fuse = apply_nunchaku_zimage_fuse_lazy_linear_patch()
    fast_disk_ok = apply_nunchaku_zimage_fast_disk_patch()
    if not lazy_fuse or not fast_disk_ok:
        schedule_nunchaku_zimage_fuse_patch_retries()

    return rotary_compat or lazy_fuse or fast_disk_ok
