<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/zhmd/v3.0.1.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

# v3.0.1 — Removing the `copy_params_into` CPU-Offload Patch (Core nunchaku 1.3.1.post1)

v3.0.1 is a patch release in the v3.0.x line. It is the **second removal step** of the staged patch withdrawal announced in the README and executed in v3.0.0: the `copy_params_into` monkey patch (`_safe_copy_params_into` / `apply_nunchaku_copy_params_patch` / `_copy_params_patched`) is removed, and the core `copy_params_into` implementation shipped in nunchaku `1.3.1.post1` runs directly.

There are no new features, no node changes, and no behavior changes to any remaining patch in this release. The requirements are unchanged from v3.0.0: **nunchaku 1.3.1+ (install the `1.3.1.post1` wheel manually from Hugging Face), Python 3.13+, PyTorch 2.16.0+cu135 (CUDA 13.5), ComfyUI-nunchaku 1.2.0+**.

---

## 1. What this release changes

- **Removed** the `copy_params_into` runtime monkey patch from `patches/nunchaku_patch.py` (`+2 / -78` lines; the file goes from 609 to 533 lines). The patch was one of the compatibility workarounds this node pack has carried for abandoned upstream components; nunchaku `1.3.1.post1` implements the hardened `copy_params_into` in the core library (`nunchaku/utils.py:336-387`), so the override is now obsolete and was hiding the core fix.
- **Startup log**: the line `Patched nunchaku.copy_params_into for safe CPU offload buffer parameter copying.` is no longer printed. The remaining patch log lines are unchanged (`Patched fuse_to_svdquant_linear ...`, `Found ZImageModelPatcher ... for fast_disk compat`, `Applying Manual Planar Injection Monkey Patch ...`, and the final `Successfully applied Nunchaku monkey patches (Qwen LoRA planar injection; Z-Image lazy Linear compat when ComfyUI defers Linear weights).`).
- **Unchanged on purpose**: all other patches and helpers (Z-Image `fuse_to_svdquant_linear` lazy-Linear patch and retry scheduler, `ZImageModelPatcher.__init__` `fast_disk` compat, QwenImage manual planar LoRA injection, `apply_rotary_emb` compat shim, `_torch_device_fallback`, the stub-module guards `_STUB_MODULE_PREFIXES` / `_module_name` / `_is_stub_module` / `_safe_target_getattr`), `prestartup_script.py`, `__init__.py`, node code, and the plan document.
- **Commits in this release** (since tag `v3.0.0`, whose commit is `3aefc4a`):
  - `aae1dc9` — `Remove copy_params_into safe CPU-offload patch (core 1.3.1.post1)` (`patches/nunchaku_patch.py`, 1 file, +2/-78)
  - `bd5f2e1` — `Add v3.0.1 changelog entry` (`RELEASE_NOTES/changelog.md`, `zhmd/changelogzh.md`, 2 files, +12/-2)

The full diff from `v3.0.0` to `v3.0.1` is `patches/nunchaku_patch.py` (+2/-78), `RELEASE_NOTES/changelog.md` (+6/-1), `zhmd/changelogzh.md` (+6/-1).

---

## 2. What the removed patch was and why it existed (full history)

The patch was introduced on **2026-08-29** in two commits six minutes apart, and shipped in **v2.6.2**:

- **`a585cf4`** (2026-08-29 13:24:03 +0900) — `fix(nunchaku): patch copy_params_into wtscale attribute mismatch in CPU offload buffers`
  - Added `_safe_copy_params_into`, `apply_nunchaku_copy_params_patch`, and the `_copy_params_patched` flag to `patches/nunchaku_patch.py`.
  - The first version copied by positional `zip` and used `delattr(md, "wtscale")` when the source module had no `wtscale`.
  - Added `md/NUNCHAKU_OFFLOAD_WTSCALE_ASSERTION_FIX.md` (239 lines; the complete technical write-up is still in this repository) and the matching v2.6.2 release note.
- **`16c49fb`** (2026-08-29 13:30:08 +0900) — `fix(nunchaku): robust named matching in copy_params_into without wtscale attribute deletion`
  - Replaced the `delattr` approach with **name-matched copying** (`named_parameters`, `named_buffers`, `named_modules`, with positional fallback when key sets differ) and **default assignment for `wtscale`** (`1.0` for `nvfp4`, `None` for `int4`) instead of attribute deletion. This is the implementation that existed until v3.0.1.

### The errors it was written to prevent (recorded in the v2.6.2 documentation)

During sampling with **Nunchaku CPU Offload** (for example Ultimate SD Upscale tiling or multi-step sampling), the upstream buffer transfer crashed with:

```text
File ".../ComfyUI/python_embeded/Lib/site-packages/nunchaku/models/utils.py", line 186, in load_block
  copy_params_into(block, self.buffer_blocks[block_idx % 2], non_blocking=non_blocking)
File ".../ComfyUI/python_embeded/Lib/site-packages/nunchaku/utils.py", line 366, in copy_params_into
  assert not hasattr(md, "wtscale")
AssertionError
```

And an attempted remedy that deleted the attribute (`delattr(md, "wtscale")`) produced a second crash on the next forward pass:

```text
File ".../nunchaku/models/linear.py", line 265, in forward_quant
  alpha=self.wtscale,
AttributeError: 'SVDQW4A4Linear' object has no attribute 'wtscale'. Did you mean: 'wcscales'?
```

### Root cause (three parts)

1. **CPU offload ping-pong buffer reuse**: `CPUOffloadManager` keeps only a small number of transformer blocks on GPU and allocates two GPU buffer blocks by deep-copying Block 0 (`self.buffer_blocks = [copy.deepcopy(blocks[0]), copy.deepcopy(blocks[0])]`). Every `step()` calls `load_block(current_block_idx + 1)`, which calls `copy_params_into(block, self.buffer_blocks[block_idx % 2], non_blocking=...)` to stream weights from CPU into the alternating GPU buffer. Because Block 0 contains quantized linear modules, the recycled buffer blocks carry `wtscale` attributes left over from earlier blocks.
2. **Upstream `assert not hasattr(md, "wtscale")` collision**: upstream `nunchaku.utils.copy_params_into` walked modules with a positional `zip(src.modules(), dst.modules())` and did:
   ```python
   if hasattr(ms, "wtscale"):
       assert hasattr(md, "wtscale")
       md.wtscale = ms.wtscale
   else:
       assert not hasattr(md, "wtscale")
   ```
   When copying a source module without `wtscale` (non-quantized layers, LoRA-injected modules, tiled sampling such as USDU, etc.) into a recycled destination buffer that still had `wtscale`, the `else` branch raised `AssertionError`. In addition, positional `zip` misaligns `ms` and `md` whenever the destination subtree has a different child count (custom wrappers, hooks, LoRA planar injection).
3. **`wtscale` must always exist**: `SVDQW4A4Linear.__init__` sets `self.wtscale = 1.0` for `precision == "nvfp4"` and `None` for `int4`; `SVDQW4A4Linear.forward_quant` always passes `alpha=self.wtscale` to `svdq_gemm_w4a4_cuda`. Deleting the attribute via `delattr` therefore breaks forward immediately.

### What the v2.6.2 patch did

`_safe_copy_params_into` (the implementation kept until v3.0.1):

- Copied parameters, buffers, and submodule attributes **by name** when the key sets match, falling back to positional `zip` only when they do not.
- For modules: if the source has `wtscale`, copy it; else if the destination has `wtscale`, write the valid default according to `precision` (`1.0` for `nvfp4`, `None` for `int4`) — **never delete the attribute**.
- `apply_nunchaku_copy_params_patch()` replaced `copy_params_into` in both `nunchaku.utils` and `nunchaku.models.utils` (the latter re-exports it via `from ..utils import copy_params_into`), guarded by `_copy_params_patched` for idempotence, and logged `Patched nunchaku.copy_params_into for safe CPU offload buffer parameter copying.`
- The patch was applied on startup from `apply_nunchaku_patch()` and its boolean included in the return expression (`return planar_ok or rotary_compat or copy_params_ok or fast_disk_ok` before this release).
- It left `site-packages` untouched (runtime monkey patch only).

---

## 3. Why it can be removed now

The unofficial fork `ussoewwin/nunchaku-unofficial` moved the fix into the core library in **nunchaku 1.3.1** (commit `56d7d93`, 2026-12-26, "Harden copy_params_into and add AWQW4A16Linear LoRA delta hooks"); the current `1.3.1.post1` wheel contains this implementation in `nunchaku/utils.py:336-387`:

- Parameters and buffers: name-matched copy when key sets are identical, positional `zip` otherwise.
- Modules: name-matched pairs when key sets are identical (`pairs = ((src_modules[n], dst_modules[n]) for n in dst_modules if n in src_modules)`), positional `zip(src.modules(), dst.modules())` otherwise.
- `wtscale`: if the source has `wtscale`, copy it **only when the destination also has `wtscale`**; else if the destination has `wtscale`, write `1.0` for `nvfp4` / `None` otherwise (`getattr(md, "precision", "int4")`). No assertions and no attribute deletion.

The only measured difference between the removed node-pack patch and the core implementation is in the positional fallback branch: the old patch wrote `md.wtscale = ms.wtscale` for every `ms` that had it (even if `md` did not), while core checks `hasattr(md, "wtscale")` first. Core is slightly more conservative, and the name-matched path (the normal case for offload buffer transfer) is identical in behavior. This was already recorded in `md/NUNCHAKU_PATCH_REMOVAL_PLAN.md` §2, where the patch is marked **REMOVE (standalone, no migration prerequisite)** — the same category that was used for `SVDQW4A4Linear.from_linear` in v3.0.0.

---

## 4. Exact code changes in this release

File: `patches/nunchaku_patch.py` only (`+2 / -78`; line numbers below are the state right before this removal, after the v3.0.0 `from_linear` removal).

| Item | Lines before removal | Disposition |
|---|---|---|
| Module flag `_copy_params_patched: bool = False` | `:17` | Removed |
| `_safe_copy_params_into(src, dst, non_blocking=True)` | `:422-464` | Removed |
| `apply_nunchaku_copy_params_patch() -> bool` | `:467-493` | Removed |
| Call `copy_params_ok = apply_nunchaku_copy_params_patch()` in `apply_nunchaku_patch()` | `:573` | Removed |
| `copy_params_ok` term in the return expression | `:608` | Removed → `return planar_ok or rotary_compat or fast_disk_ok` |
| `apply_nunchaku_patch()` docstring mention of `safe copy_params_into` | `:567` | Updated → `Apply ComfyUI-nunchaku compatibility patches (LoRA planar injection + Z-Image lazy Linear fix).` |

After the removal:

- `patches/nunchaku_patch.py` is 533 lines and still contains:
  - `apply_qwen_image_apply_rotary_emb_compat()` (`:167`) — rotary shim (kept by default)
  - `_torch_device_fallback()` (`:207`) — still used by the kept Z-Image `fuse_to_svdquant_linear` patch
  - `_make_patched_fuse_to_svdquant_linear` (`:218`), `apply_nunchaku_zimage_fuse_lazy_linear_patch` (`:292`), `schedule_nunchaku_zimage_fuse_patch_retries` (`:318`)
  - `forward_with_manual_planar_injection` (`:337`)
  - `apply_nunchaku_zimage_fast_disk_patch` (`:421`)
  - `apply_nunchaku_patch` (`:490`), `return planar_ok or rotary_compat or fast_disk_ok` (`:532`)
  - stub-module guards `_STUB_MODULE_PREFIXES` (`:256`), `_module_name` (`:259`), `_is_stub_module` (`:268`), `_safe_target_getattr` (`:282`)
- `__init__.py` was not modified (its success log line never mentioned `copy_params_into`).
- `prestartup_script.py` and all node/wrapper code were not modified.

---

## 5. Verification performed for v3.0.1

All runtime checks were executed on the actual ComfyUI environment after copying the changed file to `custom_nodes` and restarting ComfyUI; queue was empty before the restart.

Environment measured:

- ComfyUI `0.50.0` (frontend `1.62.3`), Python `3.14.11`, PyTorch `2.16.0+cu135`
- GPU: NVIDIA GeForce RTX 5060 Ti (16 GB), DynamicVRAM / comfy-aimdo `0.6.2` enabled (`DynamicVRAM support detected and enabled` in the startup log)
- Plugin `ComfyUI-nunchaku` `1.2.1` (`3a8a3a8`), core library nunchaku `1.3.1.post1`

Static checks:

- `git diff --stat`: 1 file changed, 2 insertions(+), 78 deletions(-); `git diff --check` clean.
- `git grep` across tracked `.py` files for `copy_params_into`, `_safe_copy_params_into`, `_copy_params_patched`, `copy_params_ok`, `apply_nunchaku_copy_params_patch`: **0 matches**.
- All kept patch functions and helpers present (grep list in §4); Python `compile()` syntax check passed; CRLF line endings preserved (533 CRLF, 0 LF-only).
- Repository file and live `custom_nodes` file SHA-256 matched (`ed9f0d69aa3558cb5a9fd3d4ff224e70f6ef86dfceaca70c1e7094a52f9cac37`).

Runtime checks (via ComfyUI MCP against the running ComfyUI):

1. **Restart and startup logs** (Manager reboot; port 8188 ready after 36 s; health `Recent errors: none`):
   - `Successfully applied Nunchaku monkey patches (Qwen LoRA planar injection; Z-Image lazy Linear compat when ComfyUI defers Linear weights).`
   - Kept patches confirmed in the log: `Patched fuse_to_svdquant_linear ... for ComfyUI lazy Linear`, `Found ZImageModelPatcher ... for fast_disk compat`, `Found NunchakuQwenImageTransformerBlock in nunchaku.models.transformers.transformer_qwenimage`, `Applying Manual Planar Injection Monkey Patch to NunchakuQwenImageTransformerBlock`.
   - **No `Patched nunchaku.copy_params_into ...` line** (`copy_params` log matches: 0).
   - `Error` log matches: 0.
2. **Qwen Image CPU-offload run** (the exact path that calls `CPUOffloadManager.step -> load_block -> copy_params_into` on every sampling step):
   - `NunchakuQwenImageDiTLoader` (`nunchaku_qwen_image_2512_best_quality_fp4.safetensors`, `cpu_offload="enable"`, `num_blocks_on_gpu=1`, `use_pin_memory="disable"`) + `CLIPLoader` (`Qwen2.5-VL-7B-Instruct-abliterated_converted_hswq_convrot_int8.safetensors`, `type="qwen_image"`) + `CLIPTextEncode` + `KSampler` + `VAELoader` (`qwen_image_vae.safetensors`) + `VAEDecode` + `SaveImage`.
   - Startup log confirmed `Enabling CPU offload`.
   - Settings: **1024x1024**, **10 steps**, **cfg 2.5**, **euler / simple**, **seed 42**.
   - Result: `Status: success | Completed: true`, duration **53.83 s**, prompt `ea1fa8b8-e73d-415d-9e26-1ea47a03c10f`, output `qwen_copyparam_removal_test_00001_.png`.
   - The decoded image was fetched and visually inspected: normal photographic output of a tabby cat on a wooden table matching the prompt; no artifacts.
3. **Z-Image Turbo regression run** (verify the other main path and remaining patches are unaffected):
   - `NunchakuZImageDiTLoader` (`svdq-fp4_r128-z-image-turbo.safetensors`) + `CLIPLoader` (`qwen3_4b_abliterated_hswq_convrot_int8.safetensors`, `type="lumina2"`) + `KSampler` + `VAELoader` (`zImageBase_vae.safetensors`) + `VAEDecode` + `SaveImage`.
   - Settings: **1024x1024**, **8 steps**, **cfg 1.0**, **euler / simple**, **seed 42**.
   - Result: `Status: success | Completed: true`, duration **15.29 s**, prompt `d19e9781-a83a-4e26-9292-8e6be6a2b6c9`, output `zimage_copyparam_removal_test_00001_.png`.
   - The decoded image was fetched and visually inspected: normal output; no artifacts.

---

## 6. Remaining patches and planned next steps

Unchanged in this release and still active:

| Patch | Status | Reason / evidence |
|---|---|---|
| Z-Image `fuse_to_svdquant_linear` lazy-Linear patch (+ retry scheduler) | Kept | `fuse_to_svdquant_linear` exists only in the `ComfyUI-nunchaku` plugin (`models/zimage.py:42`); nunchaku core has 0 matches. |
| `ZImageModelPatcher.__init__` `fast_disk` compat | Kept | Plugin `model_patcher/zimage.py` `ZImageModelPatcher.__init__` (`:96`) does not accept `fast_disk`, while ComfyUI 0.50 `ModelPatcher.clone()` passes it (`comfy/model_patcher.py:448`). |
| QwenImage manual planar injection (`forward_with_manual_planar_injection`) | Kept | Must be migrated to core `AWQW4A16Linear.add_lora_delta` / `clear_lora_deltas` **before** removal (`md/NUNCHAKU_PATCH_REMOVAL_PLAN.md` §3): the modulation branch in `nunchaku_code/lora_qwen.py:1640-1658` must call `mod.add_lora_delta(final_A, final_B, scale=1.0)` and register `_lora_slots["awq_mod_delta"]`, and `reset_lora_v2` (`:1799-1868`) must clear `clear_lora_deltas()` on `img_mod`/`txt_mod` before its `_lora_slots` early return (`:1801`). `_apply_lora_to_module` / `_awq_lora_forward` (`:1093-1263` / `:1131-1177`) stay for the non-modulation AWQ path. |
| `apply_rotary_emb` compat shim | Kept by default | ComfyUI 0.50 provides native `apply_rotary_emb` (`comfy/ldm/qwen_image/model.py:58`), so on this host the shim is a no-op; removing it requires deleting both call sites (`prestartup_script.py:204-213` and `patches/nunchaku_patch.py`) together. |
| Shared helpers (`_torch_device_fallback`, `_STUB_MODULE_PREFIXES`, `_module_name`, `_is_stub_module`, `_safe_target_getattr`) | Kept | Required by the kept patches above. |

Removal progress so far:

1. `SVDQW4A4Linear.from_linear` lazy-Linear patch — removed in v3.0.0 (`d8813ba`).
2. `copy_params_into` safe CPU-offload patch — removed in this release v3.0.1 (`aae1dc9`).
3. Planned next: QwenImage modulation LoRA migration to `AWQW4A16Linear.add_lora_delta` / `clear_lora_deltas`, then removal of the planar patch.
4. Remaining KEEP items: Z-Image fuse, `fast_disk`, rotary shim (optional pair removal).

---

## 7. Requirements and installation

Unchanged from v3.0.0:

- **Manual installation of the unofficial nunchaku 1.3.1 wheel is required.** Requirements: Python 3.13+, PyTorch 2.16.0+cu135 (CUDA 13.5), ComfyUI-nunchaku 1.2.0+.
- Wheels: [Hugging Face — ussoewwin/Nunchaku-Unofficial](https://huggingface.co/ussoewwin/Nunchaku-Unofficial) (v1.3.1.post1; four variants: Windows/Linux x Python 3.13/3.14).
- The full installation instructions (wheel table, Windows portable and Linux/venv install commands) are in the **How to install** section of [README.md](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/README.md) and [zhmd/README.md](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/zhmd/README.md).
- To update this node pack:

```bash
cd ComfyUI/custom_nodes/ComfyUI-QwenImageLoraLoader
git pull origin main
```

Then restart ComfyUI.

---

## 8. Links and references

- Full changelog: [`RELEASE_NOTES/changelog.md`](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/RELEASE_NOTES/changelog.md) / [`zhmd/changelogzh.md`](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/zhmd/changelogzh.md)
- Previous release notes (v3.0.0): [Release v3.0.0](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v3.0.0)
- Patch removal plan: [`md/NUNCHAKU_PATCH_REMOVAL_PLAN.md`](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/md/NUNCHAKU_PATCH_REMOVAL_PLAN.md)
- Original `copy_params_into` issue documentation (v2.6.2): [`md/NUNCHAKU_OFFLOAD_WTSCALE_ASSERTION_FIX.md`](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/md/NUNCHAKU_OFFLOAD_WTSCALE_ASSERTION_FIX.md)
- v2.6.2 release notes: [`RELEASE_NOTES/v2.6.2.md`](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/RELEASE_NOTES/v2.6.2.md)
- Unofficial nunchaku fork: [ussoewwin/nunchaku-unofficial](https://github.com/ussoewwin/nunchaku-unofficial) — core `copy_params_into` hardening was included in commit `56d7d93` (v1.3.1)
- 中文版本说明: [zhmd/v3.0.1.md](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/zhmd/v3.0.1.md)
