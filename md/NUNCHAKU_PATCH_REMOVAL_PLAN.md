# Plan: removing obsolete Nunchaku patches from ComfyUI-QwenImageLoraLoader

> **Status: PLAN ONLY (not implemented).** Every line number below was measured on `ComfyUI-QwenImageLoraLoader` `main` `3fd583b` (package version `2.7.3`) against nunchaku `1.3.1.post1` (`nunchaku-unofficial` `main` `0e9be47`). Nothing in this document has been applied yet; changes, commit, push and live deployment happen only on explicit instruction.

## 1. Purpose and scope

The core Nunchaku library now implements the fixes that this node pack originally carried as monkey patches (`nunchaku` `1.3.1` / `1.3.1.post1`, upstream fork `ussoewwin/nunchaku-unofficial`). Keeping the old patches overrides the fixed core functions and hides their behavior, and one of them (manual planar LoRA injection) is actively incompatible with the current core block `forward` signature when it lands on the wrong class.

Goal of this plan:

1. Remove the ComfyUI-QwenImageLoraLoader monkey patches whose fixes exist in Nunchaku core (`SVDQW4A4Linear.from_linear` lazy-linear fix, `copy_params_into` hardening, and the manual planar block-forward replacement).
2. Route QwenImage modulation LoRA (`img_mod[1]` / `txt_mod[1]`) through the core hook `AWQW4A16Linear.add_lora_delta` / `clear_lora_deltas` **before** removing the planar block-forward patch.
3. Keep the patches that target `ComfyUI-nunchaku` (the plugin) or ComfyUI itself, which the core library does not implement.

### 1.1 Measured environment and baselines

| Item | Measured value (2026-12-28) |
|---|---|
| This node pack (repo) | `ussoewwin/ComfyUI-QwenImageLoraLoader`, `main` `3fd583b` = `origin/main` (`__version__` = `2.7.3` at `__init__.py:5`, `pyproject.toml` `version = "2.7.3"`) |
| Working tree | clean before this plan file was created; this plan file is the only untracked addition |
| Core library | `nunchaku` `1.3.1.post1` (installed in both live Python 3.14 and the 3.13 environment; `from nunchaku.__version__ import __version__` reports `1.3.1.post1`) |
| Core hook presence | `hasattr(nunchaku.models.linear.AWQW4A16Linear, "add_lora_delta")` is `True` in both environments |
| `ComfyUI-nunchaku` plugin (live) | `3a8a3a8` (plugin working tree has pre-existing local modifications, not touched by this plan) |
| ComfyUI | `0.50.0`; `comfy/ldm/qwen_image/model.py` exports native `apply_rotary_emb` |
| GPU / PyTorch | NVIDIA GeForce RTX 5060 Ti, torch `2.16.0+cu135` |
| Key file sizes | `patches/nunchaku_patch.py` 662 lines; `prestartup_script.py` 213 lines; `nunchaku_code/lora_qwen.py` 1867 lines; `wrappers/qwenimage.py` 544 lines; `__init__.py` 157 lines |

### 1.2 Non-goals

- Do **not** modify `nunchaku` core (`csrc/`, `src/`, or its Python files) or `ComfyUI-nunchaku` (the plugin).
- Do **not** remove `transformers_qwen_vl_docstring_patch.py` (already removed), `transformers_image_processor_kwargs_patch.py`, or the source-encoding rescue in `prestartup_script.py` (they are nunchaku-independent).
- Do **not** touch live ComfyUI (no prompt submission, no restart, no file writes to a live custom_nodes copy) until explicitly instructed.

---

## 2. Inventory: what is patched and what happens to it

`apply_nunchaku_patch()` (`patches/nunchaku_patch.py:617-661`) is called from `__init__.py:56-58`. `prestartup_script.py:160-167` (path const at `:145`) loads `patches/nunchaku_patch.py` as a standalone module and calls `apply_qwen_image_apply_rotary_emb_compat()` at `prestartup_script.py:204-213`.

| Patch / function in `patches/nunchaku_patch.py` | Call site in `apply_nunchaku_patch` | Decision | Reason (measured) |
|---|---|---|---|
| `apply_svdqw4a4_lazy_linear_patch` (`:292-306`) replacing `SVDQW4A4Linear.from_linear` (`_patched_svdqw4a4_from_linear` at `:220-251`), flag `_svdq_from_linear_patched` (`:14`) | `:623` | **REMOVE** | ComfyUI-QwenImageLoraLoader's patch raises `TypeError("SVDQW4A4Linear.from_linear: linear.weight is None; pass torch_dtype= ...")` at `:234-237` when `weight` is `None` and `torch_dtype` is omitted. Core `SVDQW4A4Linear.from_linear` (`nunchaku/models/linear.py` L136-172) instead falls back to `torch_dtype=bfloat16` — ComfyUI-QwenImageLoraLoader's patch overrides and hides this core fix. Device fallback also differs: ComfyUI-QwenImageLoraLoader uses `comfy.model_management.get_torch_device()` via `_torch_device_fallback()` (`:243`), core uses `torch.cuda.current_device()` (CPU when CUDA unavailable). |
| `apply_nunchaku_copy_params_patch` (`:519-545`) replacing `copy_params_into` (`_safe_copy_params_into` at `:474-516`), flag `_copy_params_patched` (`:18`) | `:626` | **REMOVE** | Core `copy_params_into` (`nunchaku/utils.py:336-387`) already matches parameters/buffers/modules by name (positional fallback) and resets `wtscale` (`1.0` for `nvfp4`, else `None`) without asserting. Minor measured difference: ComfyUI-QwenImageLoraLoader's version writes `md.wtscale` on every `md` in `zip(src.modules(), dst.modules())` fallback; core checks `hasattr(md, "wtscale")`. Both pass existing behavior. |
| Planar forward replacement `forward_with_manual_planar_injection` (`:390`) assigned to `target_class.forward` (`:650`) | `apply_nunchaku_patch` block `:632-656` | **REMOVE** (only after Section 3 wiring) | Superseded by `AWQW4A16Linear.add_lora_delta`. Also unsafe when it lands on the core class (Section 2.1). |
| `apply_qwen_image_apply_rotary_emb_compat` (`:169-206`, helpers `:32-206`) | `:622`, plus `prestartup_script.py:204-213` | **KEEP by default** (optional removal only as a pair, Section 2.2) | ComfyUI 0.50 already has native `apply_rotary_emb`, so the shim returns "already present" and is a no-op. Removing it requires deleting both call sites together. |
| `apply_nunchaku_zimage_fuse_lazy_linear_patch` (`:345-368`) + `schedule_nunchaku_zimage_fuse_patch_retries` (`:371-387`) + `_make_patched_fuse_to_svdquant_linear` (`:254-289`) | `:624`, `:627-628` | **KEEP** | Patches `fuse_to_svdquant_linear` in `ComfyUI-nunchaku` `models/zimage.py` (`:42`), which does not exist in Nunchaku core (measured: 0 matches in core). |
| `apply_nunchaku_zimage_fast_disk_patch` (`:548-614`) | `:625` | **KEEP** | `ZImageModelPatcher.__init__` in plugin `model_patcher/zimage.py` does not accept `fast_disk` while ComfyUI 0.50 `ModelPatcher.clone` passes it. Core Nunchaku does not cover it. |
| Shared helpers `_torch_device_fallback` (`:209-217`), `_module_name` (`:312-318`), `_is_stub_module` (`:321-332`), `_safe_target_getattr` (`:335-342`), and constant `_STUB_MODULE_PREFIXES` (`:309`) | — | **KEEP** (do **not** delete with `from_linear`) | `_torch_device_fallback` is used at `:243` (`from_linear`) **and** at `:277` inside `_make_patched_fuse_to_svdquant_linear` (kept). `_STUB_MODULE_PREFIXES` is used by `_is_stub_module` (`:332`); `_module_name` / `_is_stub_module` / `_safe_target_getattr` are used by kept `fuse` (`:351-358`) and `fast_disk` (`:575-577`) patches (stub-module protection, v2.7.3). Deleting them breaks kept patches with `NameError`. |

### 2.1 Why the planar patch must go (and what it does today)

Measured behavior of `apply_nunchaku_patch` when locating `NunchakuQwenImageTransformerBlock` (`:633-650`):

1. `from nunchaku.models.qwenimage import NunchakuQwenImageTransformerBlock` (`:635`) — **this module path does not exist in core** (core class is at `nunchaku.models.transformers.transformer_qwenimage`). It raises `ImportError` and is swallowed.
2. Fallback scan (`:642-646`): iterates `sys.modules` for `"qwenimage" in module_name and hasattr(module, "NunchakuQwenImageTransformerBlock")` and **breaks on the first match**.
   - Order A (normal ComfyUI startup: `ComfyUI-nunchaku` plugin `models/qwenimage` loaded before ComfyUI-QwenImageLoraLoader): `target_class` = **plugin** block. Planar forward replaces the plugin block's `forward` (whose `img_mod[1]` / `txt_mod[1]` are `AWQW4A16Linear`, plugin `models/qwenimage.py:30,376,385`). Modulation LoRA works only here because `forward_with_manual_planar_injection` reads `img_mod[1]._nunchaku_lora_bundle` (`:406-412`, `:417-423`).
   - Order B (`nunchaku` core `transformer_qwenimage` appears in `sys.modules` before plugin `models/qwenimage`): `target_class` = **core** block. Core `NunchakuQwenImageTransformer2DModel` calls block `forward` with `joint_attention_kwargs=` and `modulate_index=` (`nunchaku/models/transformers/transformer_qwenimage.py:580-581`), which `forward_with_manual_planar_injection` (`:390-398`) does **not** accept → `TypeError: ... got an unexpected keyword argument 'joint_attention_kwargs'`. Meanwhile the plugin block is left unpatched, so modulation LoRA silently does nothing on plugin models.
3. Even in Order A, the `compose_loras_v2` modulation branch (`lora_qwen.py:1640-1657`) sets `mod._nunchaku_lora_bundle` **without** registering a `_lora_slots` entry (`_lora_slots` entries are only added inside `_apply_lora_to_module` at `lora_qwen.py:1183-1186`, `:1227-1243`, which the modulation branch skips). Therefore `reset_lora_v2` (which iterates `model._lora_slots`) never clears `_nunchaku_lora_bundle` on modulation layers → **modulation LoRA cannot be reset and accumulates/sticks across LoRA changes**.

### 2.2 Rotary shim handling (default: keep)

`apply_qwen_image_apply_rotary_emb_compat` (`patches/nunchaku_patch.py:169-206`) is called from **two** places:

1. `apply_nunchaku_patch()` at `patches/nunchaku_patch.py:622` (module `__init__.py` import path).
2. `prestartup_script.py:204-213` via the standalone module loaded at `prestartup_script.py:160-167` (runs before `__init__.py`).

On this host ComfyUI 0.50 provides `apply_rotary_emb` natively, so the shim is a no-op (`skipped: ComfyUI already exports apply_rotary_emb`). Default decision in this plan: **keep it** (it costs one function call per startup and protects environments with older ComfyUI that still import `apply_rotary_emb` from ComfyUI's nunchaku plugin sources). If its removal is instructed as well, delete both call sites (`prestartup_script.py:204-213` and `patches/nunchaku_patch.py:622`) together with its helpers (`:17,20-30,32-206`) and `prestartup_script.py` `_patch_module` load (`:145` `_NUNCHAKU_PATCH_PATH`, `:159-167`). Keep `prestartup_script.py` `_load_patch_module` (`:150-157`) and `_PATCH_DIR` (`:144`) — they are still used by the docstring and ImageProcessorKwargs patch loaders at `:170` and `:187`.

---

## 3. Migration of modulation LoRA to `AWQW4A16Linear.add_lora_delta`

### 3.1 Hook contract (core, `nunchaku/models/linear.py`)

Measured in `1.3.1.post1` (`nunchaku/models/linear.py`):

- `AWQW4A16Linear.forward` (`:389-399`):
  ```python
  lora_deltas = getattr(self, "lora_deltas", None)
  if lora_deltas:
      orig_shape = x.shape
      x_flat = x.reshape(-1, self.in_features)
      delta = None
      for a, b, scale in lora_deltas:
          term = (x_flat.to(dtype=a.dtype) @ a.t()) @ b.t() * scale
          delta = term if delta is None else delta + term
      delta = delta.reshape(*orig_shape[:-1], self.out_features).to(dtype=output.dtype)
      output = output + delta.to(device=output.device)
  ```
- `add_lora_delta(self, lora_down, lora_up, scale=1.0)` (`:401-414`): appends `(lora_down.detach(), lora_up.detach(), float(scale))` to `self.lora_deltas`. Expects `lora_down` (`a`) shape `[rank, in_features]` and `lora_up` (`b`) shape `[out_features, rank]`.
- `clear_lora_deltas(self)` (`:416-418`): sets `self.lora_deltas = []`.

### 3.2 Mathematical equivalence with planar injection

Both the core block (`nunchaku/models/transformers/transformer_qwenimage.py:269,273`) and the plugin block (`models/qwenimage.py:460,464`) compute:

```python
img_mod_params = self.img_mod(temb)  # img_mod = nn.Sequential(SiLU, AWQW4A16Linear)
```

`forward_with_manual_planar_injection` computes (`:405-414`):

```python
img_mod_params = self.img_mod(temb)
input_tensor = self.img_mod[0](temb)                 # = SiLU(temb)
lora = (input_tensor.to(dtype=A.dtype) @ A.t()) @ B.t()
img_mod_params = img_mod_params + lora.to(dtype=img_mod_params.dtype, device=img_mod_params.device)
```

`AWQW4A16Linear` sits at `img_mod[1]`, so inside its `forward` the input `x` is exactly `SiLU(temb)`. With `scale=1.0`, `add_lora_delta` adds `((SiLU(temb)) @ A.T) @ B.T` to `img_mod(temb)` **before** the downstream `view(B, -1, 6).transpose(1, 2).reshape(B, -1)` reshape — the exact same value and position as planar injection.

**`scale` must be `1.0`** because `compose_loras_v2` already bakes LoRA strength into `all_B_scaled` (`(B * scale)` at `lora_qwen.py:1585`, concatenated into `final_B` at `:1623`).

**`x.dtype` note**: `add_lora_delta` computes `(x_flat.to(a.dtype) @ a.t())` (FP16 matmul when `A` is FP16, then cast back to `output.dtype`), identical to planar's `input_tensor.to(dtype=A.dtype) @ A.t()`. Both use `x` (`SiLU(temb)`), not `temb`.

### 3.3 Files and exact changes (line numbers at baseline `3fd583b`)

#### A. `nunchaku_code/lora_qwen.py`

1. **Modulation application branch (`:1640-1658`)** — replace ad-hoc attribute storage with core hook:
   - Replace `mod._nunchaku_lora_bundle = (final_A, final_B)` (`:1648`) with:
     ```python
     if hasattr(mod, "add_lora_delta"):
         mod.add_lora_delta(final_A, final_B, scale=1.0)
     else:
         # Only reachable if nunchaku core lacks the hook (pre-1.3.1 core); log and skip rather than silently doing nothing
         logger.error(f"[AWQ_MOD] {resolved_name}: AWQW4A16Linear.add_lora_delta not available (nunchaku core too old)")
         continue
     ```
   - Remove the `_lora_original_forward` restore block (`:1650-1653`): this branch never wraps `mod.forward`, and restoring an old `_lora_original_forward` here could strip a wrapper from another path.
   - Remove `mod._is_modulation_layer = True` (`:1656`) and the unreachable `if is_awq_w4a16 and is_modulation_layer:` inside `else:` (`:1662-1663` — `is_modulation_layer` is constant between `:1634` and `:1662`, so the inner check in `else` is dead code).
   - Keep `should_apply_awq_mod` gating (`:1577-1589`): when `apply_awq_mod` is False / `"auto"` with default disabled, `all_A` stays empty and `continue` skips modulation as before. Behavior for `apply_awq_mod=False` (e.g. Z-Image loaders) is unchanged.
   - **Register in `_lora_slots` with a dedicated type** right after `add_lora_delta` so `model._lora_slots` reflects applied work:
     ```python
     if not hasattr(model, "_lora_slots"):
         model._lora_slots = {}
     model._lora_slots[resolved_name] = {"type": "awq_mod_delta"}
     ```
     Consequences (measured against `lora_qwen.py`):
     - `wrappers/qwenimage.py:352` and `wrappers/qwenimage_v2.py:261` `has_slots` retry guards stay `True` when modulation LoRA is applied (no spurious full recompose).
     - `set_lora_strength_v2` (`:1776-1796`) and any `proj_up` scaling loop skip entries with `"base_rank" not in info` (`:1789`) → `awq_mod_delta` entries are not touched (safe).

2. **`reset_lora_v2` (`:1799-1868`)** — must clear core `lora_deltas` **unconditionally**:
   - Current early return at `:1801`:
     `if not hasattr(model, "_lora_slots") or not model._lora_slots: return`
     would skip clearing core deltas if `_lora_slots` is empty (e.g. after partial clear or external call).
   - Required structure:
     ```python
     def reset_lora_v2(model: nn.Module) -> None:
         # 1) Always clear core AWQW4A16Linear LoRA deltas on modulation linears, independent of _lora_slots
         for mod_name, mod in model.named_modules():
             if ("img_mod" in mod_name or "txt_mod" in mod_name) and hasattr(mod, "clear_lora_deltas"):
                 mod.clear_lora_deltas()

         # 2) Keep the original _lora_slots guard for the other slot types
         if not hasattr(model, "_lora_slots") or not model._lora_slots:
             # still ensure model-level flags are consistent
             model._lora_strength = 1.0
             return
         ...
     ```
   - Add an explicit branch inside the `reset_lora_v2` loop for `module_type == "awq_mod_delta"` (call `module.clear_lora_deltas()` if present — already covered by step 1, belt-and-braces) and remove `"_nunchaku_lora_bundle"` / `"_is_modulation_layer"` cleanup only for paths that no longer set them (keep cleanup of legacy attributes in the `awq_w4a16` branch at `:1854` for compatibility with non-modulation AWQ `_awq_lora_forward` at `:1131-1177`, which still uses `_nunchaku_lora_bundle` and `_lora_original_forward`).
   - **Important**: `_apply_lora_to_module` (`:1093-1263`) and its `_awq_lora_forward` (`:1131-1177`) are **still used by the non-modulation AWQ fallback path** (`:1660` when `is_modulation_layer` is False on an `AWQW4A16Linear`). **Do not delete `_apply_lora_to_module` or `_awq_lora_forward`** in this removal; only delete dead legacy references in the modulation branch.

3. **Double-addition check**:
   - With modulation handled by `mod.add_lora_delta(...)`, `mod.forward` stays the core `AWQW4A16Linear.forward` (never wrapped by `_awq_lora_forward` for modulation layers).
   - Core `lora_deltas` is the **only** source of modulation delta. `_nunchaku_lora_bundle` on `img_mod[1]`/`txt_mod[1]` is never set anymore.
   - Non-modulation AWQ layers still go through `_apply_lora_to_module` (`_awq_lora_forward`) and are not touched by `lora_deltas`. No double addition.

#### B. `patches/nunchaku_patch.py`

Delete from `patches/nunchaku_patch.py` (line ranges exclude trailing blank lines; collapse adjacent blank lines to two after editing):

- `forward_with_manual_planar_injection` (`:390-471`)
- `apply_svdqw4a4_lazy_linear_patch` (`:292-306`) and `_patched_svdqw4a4_from_linear` (`:220-251`), plus module flag `_svdq_from_linear_patched` (`:14`)
- `apply_nunchaku_copy_params_patch` (`:519-545`) and `_safe_copy_params_into` (`:474-516`), plus module flag `_copy_params_patched` (`:18`)

Keep in `patches/nunchaku_patch.py`:

- Rotary helpers (`:17`, `:20-30`, `:32-206`) — only if rotary is kept (Section 2.2).
- `_torch_device_fallback` (`:209-217`) — **required** by `_make_patched_fuse_to_svdquant_linear` at `:277`.
- `_STUB_MODULE_PREFIXES` (`:309`), `_module_name` (`:312-318`), `_is_stub_module` (`:321-332`), `_safe_target_getattr` (`:335-342`), `_make_patched_fuse_to_svdquant_linear` (`:254-289`), `apply_nunchaku_zimage_fuse_lazy_linear_patch` (`:345-368`), `schedule_nunchaku_zimage_fuse_patch_retries` (`:371-387`), `apply_nunchaku_zimage_fast_disk_patch` (`:548-614`) and its module globals `_zimage_fast_disk_patched` / `_ZIMAGE_FAST_DISK_TAG` (`:15-16`).

Update `apply_nunchaku_patch()` (`:617-661`):

- Remove calls to removed patches:
  - `lazy_from = apply_svdqw4a4_lazy_linear_patch()` (`:623`)
  - `copy_params_ok = apply_nunchaku_copy_params_patch()` (`:626`)
  - the whole `planar_ok` block (`:630-659`, `planar_ok = False` at `:630` through `logger.error("Failed to apply Nunchaku planar patch: %s", e)` at `:659`) including the `sys.modules` scan (`:642-646`), `target_class.forward = forward_with_manual_planar_injection` (`:650`), and `planar_ok` in the return expression (`:661`).
- Resulting body keeps: `rotary_compat` (if rotary kept), `lazy_fuse`, `fast_disk_ok`, `schedule_nunchaku_zimage_fuse_patch_retries()`, and returns `lazy_fuse or fast_disk_ok` (plus `rotary_compat` if rotary is kept).
- Update the docstring of `apply_nunchaku_patch` (`:618-621`) to match what remains (remove references to `lazy Linear fixes` / `copy_params_into` / planar).

#### C. `__init__.py` (`:54-68`)

- Keep `from .patches.nunchaku_patch import apply_nunchaku_patch` and `apply_nunchaku_patch()` (still needed for `fuse` / `fast_disk` and optionally rotary).
- Update the log text at `:58-61` (currently `"Successfully applied Nunchaku monkey patches (Qwen LoRA planar injection; Z-Image/SVDQ lazy Linear compat when ComfyUI defers Linear weights)."` — it mentions removed features) to describe only what remains (Z-Image `fuse_to_svdquant_linear` / `fast_disk` compat; rotary if kept).
- Update the else-branch warning at `:63-65` (currently mentions `NunchakuQwenImageTransformerBlock`, which is no longer patched).

#### D. `prestartup_script.py` (`:159-167`, `:204-213`)

- Unchanged by default (rotary shim kept; it loads `patches/nunchaku_patch.py` to call `apply_qwen_image_apply_rotary_emb_compat`).
- **If rotary shim is also removed (optional, Section 2.2)**: both `prestartup_script.py:204-213` (and `_patch_module` load `:145,159-167`, keeping `_load_patch_module` `:150-157`) and `apply_nunchaku_patch` (`patches/nunchaku_patch.py:622`) plus the rotary helpers (`:17,20-30,32-206`) must be removed **in the same change set**. Removing only one side leaves an inconsistent shim path.

### 3.4 What happens to `README.md`, changelog and release notes (not part of code logic)

When implemented and on explicit instruction:

- Update `README.md` only where it describes `apply_nunchaku_patch` / planar injection (search `planar`, `nunchaku_patch` before editing; measured search needed at edit time — this plan does not assume specific README line numbers).
- Changelog convention in this repository: English entries go in `RELEASE_NOTES/changelog.md` (note: at `RELEASE_NOTES/changelog.md`, linked from `zhmd/changelogzh.md`), Chinese entries in `zhmd/changelogzh.md`, with version detail notes in `RELEASE_NOTES/v<version>.md` and `zhmd/v<version>.md`. Bump `__init__.py` `__version__` and `pyproject.toml` `version` only when instructed.

---

## 4. Behavior change summary (what differs after removal)

| Scenario | Before removal (with `1.3.1.post1`) | After removal |
|---|---|---|
| Lazy linear (`weight=None`, no `torch_dtype`) in `SVDQW4A4Linear.from_linear` | ComfyUI-QwenImageLoraLoader `_patched_svdqw4a4_from_linear` overrides core → raises `TypeError` (`:234-237`, `pass torch_dtype=`) | Core behavior: creates layer with `torch_dtype=bfloat16` |
| `copy_params_into` (`wtscale` mismatch) | ComfyUI-QwenImageLoraLoader `_safe_copy_params_into` runs | Core `copy_params_into` runs (same name-match + `wtscale` reset semantics) |
| QwenImage modulation LoRA on plugin block | Works via planar block forward only if the ComfyUI-QwenImageLoraLoader patch is applied to the plugin block | Works on **both** core block and plugin block via `AWQW4A16Linear.forward` `lora_deltas` |
| QwenImage modulation LoRA on core block (`nunchaku` model path) | Broken or `TypeError` (Order B) | Works |
| Modulation LoRA reset / LoRA set switch (`reset_lora_v2`) | Broken (modulation not in `_lora_slots` → `clear` never called) | Works (`clear_lora_deltas()` + `_lora_slots` cleanup) |
| `joint_attention_kwargs` / `modulate_index` passed to core block | Risk of `TypeError` if planar patched core class | No longer replaced → core signature works |

---

## 5. Verification plan (run before any push / live install)

All verification below runs in separate processes against repo files and test models — **no prompt submission to a running live ComfyUI**.

### 5.1 Static checks

1. Syntax compile (`python -B -m py_compile` with `PYTHONDONTWRITEBYTECODE=1` so no `.pyc` lands in the repo) on every changed `.py`.
2. Grep checks on changed files:
   - `forward_with_manual_planar_injection`: **0 matches** in `patches/nunchaku_patch.py` and `__init__.py` (outside this plan md and historical changelog).
   - `_nunchaku_lora_bundle` in `lora_qwen.py`: **only** inside `_apply_lora_to_module` (non-modulation path, `:1126-1178`) and legacy cleanup in `reset_lora_v2`.
   - `add_lora_delta` present in the modulation branch; `clear_lora_deltas` present at the top of `reset_lora_v2`.
   - `_torch_device_fallback`, `_module_name`, `_is_stub_module`, `_safe_target_getattr` still present and resolvable.
   - Line endings unchanged (`git diff --check`, no mixed CRLF/LF introduced).
3. Live-environment sync note: repository edits do not change the live `custom_nodes` copy. Sync to live happens only on explicit instruction.

### 5.2 Python probe checks (isolated subprocess, nunchaku `1.3.1.post1`)

1. **Import and identity checks**:
   - `nunchaku.models.linear.SVDQW4A4Linear.from_linear` is unchanged after `apply_nunchaku_patch()` (identity comparison `before is after`).
   - `nunchaku.utils.copy_params_into` is unchanged after `apply_nunchaku_patch()`.
   - Core `NunchakuQwenImageTransformerBlock.forward` (`nunchaku.models.transformers.transformer_qwenimage`) and plugin `NunchakuQwenImageTransformerBlock.forward` are both **not** `forward_with_manual_planar_injection`.
   - `apply_nunchaku_patch()` returns `True` on a system with plugin `fuse` / `fast_disk` targets (kept patches still install).
2. **`from_linear` lazy path**:
   - `nn.Linear(64, 32)` with `linear.weight = None`, call `SVDQW4A4Linear.from_linear(linear)` with no `torch_dtype` → constructs without exception, parameters `torch.bfloat16`.
3. **`copy_params_into` `wtscale` reset**:
   - Destination module with `wtscale = 1.25`, source counterpart without `wtscale` → after `copy_params_into`, destination `wtscale` reset (`None` or `1.0` per precision) and no `AssertionError`.
4. **Modulation LoRA math + reset probe** (using real `AWQW4A16Linear` on CUDA):
   - Instantiate `AWQW4A16Linear` on CUDA with small dims (e.g. `dim=256`, `out=6*256`, `group_size=64`), run input `x` through it to get base `y0`.
   - Add `a, b` via `mod.add_lora_delta(a, b, scale=1.0)` → `y1`; check `y1 - y0` equals `(x @ a.T) @ b.T` (tolerance for FP16/bf16 rounding, e.g. cosine > 0.9999 and max abs error reported).
   - Call `clear_lora_deltas()` → output equals `y0`.
   - Full `reset_lora_v2(model)` on a dummy container module containing `transformer_blocks.0.img_mod = nn.Sequential(SiLU, AWQW4A16Linear(...))` and `txt_mod` likewise, with **empty** `_lora_slots` → verifies `lora_deltas` is `[]` and subsequent forward equals `y0` (tests the early-return fix).
5. **Composition end-to-end probe (no ComfyUI server)**:
   - Call `compose_loras_v2(model, [(lora_path_or_dict, strength)], apply_awq_mod=True)` on a small synthetic `nn.Module` with `transformer_blocks.*.img_mod[1]`/`txt_mod[1]` and one attention `AWQW4A16Linear` (`to_q`/`to_v`) in a standalone script:
     - modulation layers have non-empty `lora_deltas` and `model._lora_slots` has `awq_mod_delta` entries;
     - attention layer forward produces expected delta (via `_awq_lora_forward`);
     - calling `compose_loras_v2(model, [(other_lora, strength)], apply_awq_mod=True)` replaces rather than accumulates (base comparison after `reset_lora_v2` matches original `y0`);
     - with `apply_awq_mod=False`, modulation `lora_deltas` stay empty.
   - Also test the two `sys.modules` orders (Order A plugin-first, Order B `nunchaku` core first) and confirm **both** yield identical modulation behavior with no `TypeError`.

### 5.3 Acceptance gate before live install

- All checks in Sections 5.1 and 5.2 pass with recorded measured numbers (no "probably works").
- On explicit instruction only: copy changed files to live `custom_nodes` (worktree sync, no `git pull` ref change, no `push`), verify hashes match, and the maintainer runs live ComfyUI verification.
- No tag, release, version bump or `push` without explicit instruction.
