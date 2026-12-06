<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/zhmd/v2.7.3.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

This document covers one change: the module scan that applies this pack's nunchaku compatibility
patches no longer stops when an unrelated pack has put a stub module in `sys.modules`.

The scan walks every entry of `sys.modules` and asks each module whether it carries a certain
attribute. A stub whose `__getattr__` raises was enough to end the scan, and with it every patch
that had not been applied yet. The change makes the question safe to ask.

## 1. What the problem was

### 1.1 The report

A user's ComfyUI start-up log carried this line:

```
[ERROR] Error importing/applying Nunchaku monkey patch: _C_flashattention unavailable
```

The node loaded, no node was missing from the list, and the message named a symbol that appears
nowhere in this repository. That is the shape of a failure that is reported one layer above its
cause: `__init__.py` catches whatever `apply_nunchaku_patch()` raises, so the message survives but
the place where it started does not.

### 1.2 Where the name actually comes from

`_C_flashattention` is an xformers extension module. It is not imported by this pack. Measured:
this repository contains no `xformers` import at all, and the installed `nunchaku._C` exposes
`QuantizedFluxModel`, `QuantizedGEMM`, `QuantizedSanaModel`, `Tensor`, `ops` and `utils` - there is
no `flashattention` attribute to find there either.

Two facts made the message appear anyway:

| Fact | Measured |
| --- | --- |
| xformers is not installed in the environment | `No module 'xformers'. Proceeding without it.` at start-up |
| Another pack registers a stub under that name | `ComfyUI-Kandinsky-ImageSR-with-TensorRT`, `src/optimization/compatibility.py`, `ensure_xformers_flash_compat()` |

That pack pre-tests `xformers._C_flashattention`, and when the import fails it installs a module
object whose `__getattr__` raises:

```python
class _FailingStub(types.ModuleType):
    def __getattr__(self, name):
        raise ImportError("_C_flashattention unavailable")
```

Every attribute lookup on that object raises, including lookups this pack makes.

### 1.3 What the scan was doing

`patches/nunchaku_patch.py` has two functions that identify their target by walking `sys.modules`:
`apply_nunchaku_zimage_fuse_lazy_linear_patch()` and `apply_nunchaku_zimage_fast_disk_patch()`.
Both probed each module with `hasattr` / `getattr`.

`hasattr(obj, name)` swallows `AttributeError` and nothing else. Against the stub above it therefore
raises `ImportError` out of the probe, and that exception left `apply_nunchaku_patch()` in the middle
of its sequence.

### 1.4 What was lost while it stopped

`apply_nunchaku_patch()` runs its steps in order. Reproduced with the same stub installed first
(measured stack trace):

```
nunchaku_patch.py line 587  in apply_nunchaku_patch
    lazy_fuse = apply_nunchaku_zimage_fuse_lazy_linear_patch()
nunchaku_patch.py line 318  in apply_nunchaku_zimage_fuse_lazy_linear_patch
    hasattr(mod, "fuse_to_svdquant_linear")
ImportError: _C_flashattention unavailable
```

Everything after `apply_svdqw4a4_lazy_linear_patch()` was never reached:

| Step | State while the stub stopped the scan |
| --- | --- |
| `apply_qwen_image_apply_rotary_emb_compat()` | applied (before the failure) |
| `apply_svdqw4a4_lazy_linear_patch()` | applied (before the failure) |
| `apply_nunchaku_zimage_fuse_lazy_linear_patch()` | **not applied** |
| `apply_nunchaku_zimage_fast_disk_patch()` | **not applied** |
| `apply_nunchaku_copy_params_patch()` | **not applied** |
| Manual planar injection into `NunchakuQwenImageTransformerBlock` | **not applied** |

The Qwen LoRA stack depends on the planar injection and on `copy_params_into`, so the visible
consequence was not a crash but LoRA behaviour that no longer matched what the pack documents.

## 2. The essential cause

### 2.1 `hasattr` is not a safe question to ask an arbitrary module

Python converts only `AttributeError` into `False`. A module-level `__getattr__` that raises
anything else propagates, and a stub designed to deny every attribute is exactly that case. The scan
was therefore letting a module it does not control decide whether the scan continues.

### 2.2 Reading `__name__` had the same defect

The first attempt at a guard read `getattr(module, "__name__", "")`. On the stub this raises too,
because `__name__` is an attribute lookup like any other. Measured directly:

```
_FailingStub.__getattr__ raises on __name__   -> object.__getattribute__(stub, "__name__") = "xformers._C_flashattention"
```

`object.__getattribute__` reads the real slot without consulting the module's `__getattr__`, which
is what the final code uses.

### 2.3 The namespaces are known in advance

`xformers` and `flash_attn` are never patch targets here; the patches only ever touch ComfyUI and
nunchaku modules. Skipping those two namespaces costs nothing and removes the whole class of
failing stubs from the scan.

## 3. Files modified

| File | Change | Lines |
| --- | --- | --- |
| `patches/nunchaku_patch.py` | three helpers added, two module scans made stub-safe | +46 / -9 |

No other file changed. The pack that registers the stub is untouched, and the nunchaku package and
its kernels are not modified.

## 4. Full code

### 4.1 The three helpers, as added

```python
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
```

### 4.2 The fuse-Linear scan, after the change

```python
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
```

### 4.3 The `ZImageModelPatcher` scan, after the change

```python
        if module is None or _is_stub_module(module):
            continue
        candidate = _safe_target_getattr(module, "ZImageModelPatcher")
        if isinstance(candidate, type) and (
            "nunchaku" in module_name or module_name.endswith("model_patcher.zimage")
        ):
            target_class = candidate
            logger.info("Found ZImageModelPatcher in %s for fast_disk compat.", module_name)
```

## 5. What it means

### 5.1 What is guaranteed now

| Guarantee | How it is enforced |
| --- | --- |
| A stub module cannot abort the patch pass | the scan skips `xformers` / `flash_attn` before probing them |
| Reading a module name never triggers `__getattr__` | `_module_name()` uses `object.__getattribute__` |
| A lookup that raises counts as "absent", not as a crash | `_safe_target_getattr()` catches `AttributeError`, `ImportError` and `TypeError` |
| Ordinary modules are still found | the skip is a name prefix test; every ComfyUI and nunchaku module keeps being scanned |
| Real errors are still visible | the scan returns "absent" instead of raising; `apply_nunchaku_patch()` reports its verdict as before |

### 5.2 Measured verification

Run with the installation's interpreter, with the failing stub registered in `sys.modules` before
the patch module is loaded:

| Check | Result |
| --- | --- |
| `_module_name(stub)` | `'xformers._C_flashattention'` |
| `_is_stub_module(stub)` | `True` |
| `_safe_target_getattr(stub, "x")` | `None` (no exception) |
| `_is_stub_module(json)` | `False` |
| `_safe_target_getattr(json, "dumps")` | returns the function |
| `_safe_target_getattr(json, "nope")` | `None` |
| `apply_nunchaku_patch()` | returns `True` |

And the full pass, before and after, on the same host:

| Step | Before | After |
| --- | --- | --- |
| `apply_qwen_image_apply_rotary_emb_compat()` | applied | applied |
| `apply_svdqw4a4_lazy_linear_patch()` | applied | applied |
| `apply_nunchaku_zimage_fuse_lazy_linear_patch()` | `ImportError` | returns without raising |
| `apply_nunchaku_zimage_fast_disk_patch()` | not reached | runs |
| `apply_nunchaku_copy_params_patch()` | not reached | `Patched nunchaku.copy_params_into ...` |
| planar injection | not reached | `Applying Manual Planar Injection Monkey Patch to ...` |
| `apply_nunchaku_patch()` | raised | `True` |

The two scans that identify a ComfyUI-nunchaku target still report "not found" on a host where
that package is not imported yet in the same process - that is their normal retry path, unchanged
by this fix.

### 5.3 What it costs

Nothing. The added work per module is one `object.__getattribute__` call and a `str.startswith`.
The scans run once at start-up, plus the existing retry timer while a target is still missing.

### 5.4 Limits, stated plainly

- The prefix list is `("xformers", "flash_attn")`. A future pack that registers a failing stub
  under a different name is not skipped by name; it is still handled by
  `_safe_target_getattr()`, which cannot raise, but it will be probed once per scan.
- This fix does not make xformers work, and it does not remove the other pack's stub. It only
  stops that stub from deciding whether these patches run.
- The scan still reads the live `sys.modules`, so load order still matters for *finding* a target;
  the retry timer covers the order where this pack loads first.

### 5.5 How to reproduce the verification

```python
import sys, types, importlib.util

class _FailingStub(types.ModuleType):
    def __getattr__(self, name):
        raise ImportError("_C_flashattention unavailable")

sys.modules["xformers._C_flashattention"] = _FailingStub("xformers._C_flashattention")

spec = importlib.util.spec_from_file_location("np", "patches/nunchaku_patch.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
print(module.apply_nunchaku_patch())   # True, with every step above reached
```