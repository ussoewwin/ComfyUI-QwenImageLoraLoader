<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/zhmd/v3.0.4.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

# v3.0.4 — Qwen Modulation LoRA on Core `add_lora_delta` (Manual Planar Patch Removed)

v3.0.4 removes the QwenImage manual planar LoRA injection and moves AWQ modulation-layer LoRA (`img_mod` / `txt_mod`) onto the nunchaku core hook `AWQW4A16Linear.add_lora_delta` / `clear_lora_deltas`, following the patch removal plan documented in `md/NUNCHAKU_PATCH_REMOVAL_PLAN.md` (section 3: migrate modulation LoRA first, then remove the planar block-forward patch).

Two bugs that surfaced while implementing and verifying this migration are fixed in the same release. One caused a `mat2 is on cpu` runtime crash under CPU offload, and the other prevented plain-attribute `lora_deltas` from reaching CPUOffloadManager's ping-pong buffer blocks. Both fixes are limited to modulation `lora_deltas` and do not touch non-modulation LoRA paths.

The remaining patches (Z-Image `fuse_to_svdquant_linear` lazy-Linear, `ZImageModelPatcher` `fast_disk` compat, `apply_rotary_emb` compat) are unchanged. The requirements are unchanged: **nunchaku 1.3.1+ (install the `1.3.1.post2` wheel manually from Hugging Face), Python 3.13+, PyTorch 2.16.0+cu135 (CUDA 13.5), ComfyUI-nunchaku 1.2.0+**.

---

## 1. Changes in this release

| File | Change | Lines |
|---|---|---|
| `patches/nunchaku_patch.py` | Deleted `forward_with_manual_planar_injection` and the `planar_ok` block in `apply_nunchaku_patch()`; updated its docstring and return value | +3 / -118 |
| `nunchaku_code/lora_qwen.py` | Modulation branch routes through `add_lora_delta`; `reset_lora_v2` clears `clear_lora_deltas()`; two offload bug fixes; report label updated | +96 / -26 |
| `__init__.py` | Patch success/warning log text updated to describe the remaining patches; `__version__` `3.0.3` -> `3.0.4` | +5 / -4 |
| `pyproject.toml` | `version` `3.0.3` -> `3.0.4` | +1 / -1 |
| `nodes/lora/qwenimage_v1.py` | `apply_awq_mod` tooltip updated (`add_lora_delta` hook instead of manual planar injection) | +1 / -1 |
| `README.md` / `zhmd/README.md` | AWQ modulation descriptions updated in both languages | +2 / -2 each |
| `RELEASE_NOTES/changelog.md` / `zhmd/changelogzh.md` | Added `v3.0.4` entries; previous headings moved to `### v3.0.3` | +9 / -1 each |

Full diff from `v3.0.3` to `v3.0.4`: 9 files changed, 128 insertions(+), 156 deletions(-).

Commits in this release (since tag `v3.0.3`, commit `c6fdb85`):

- `2689e6d` — `Route Qwen modulation LoRA through add_lora_delta and remove the planar patch` (6 files, +108/-152)
- `8a315c7` — `Add v3.0.4 changelog entry` (`RELEASE_NOTES/changelog.md`, `zhmd/changelogzh.md`, 2 files, +18/-2)
- `a2d1932` — `chore(release): bump version to 3.0.4` (`__init__.py`, `pyproject.toml`, 2 files, +2/-2)

---

## 2. What changed: modulation LoRA without the planar block patch

### 2.1 Why the planar patch could be removed now

The manual planar injection replaced `NunchakuQwenImageTransformerBlock.forward` on the block class to add `(SiLU(temb) @ A.T) @ B.T` on top of `self.img_mod(temb)`. The removal plan recorded why that design had become a liability: the class lookup scanned `sys.modules` and replaced `forward` on whichever block class it found first (plugin class or nunchaku core class), while the `forward` signatures differ (`timestep_zero_index` on the plugin, `joint_attention_kwargs` / `modulate_index` on core).

With modulation LoRA routed through `AWQW4A16Linear` itself, `mod` sits at `img_mod[1]` / `txt_mod[1]` (an `nn.Sequential(SiLU, AWQW4A16Linear)`), so inside `AWQW4A16Linear.forward` the input `x` is already `SiLU(temb)`. Core `AWQW4A16Linear.forward` computes `((x_flat.to(a.dtype) @ a.t()) @ b.t()) * scale` over `self.lora_deltas` and adds it to the layer output before the block's modulation reshape — the same math and position as the old planar injection.

### 2.2 Exact behavior of the migration (`nunchaku_code/lora_qwen.py`)

- Modulation application branch (`compose_loras_v2`):
  - `mod.add_lora_delta(final_A, final_B, scale=1.0)` with a `hasattr` guard (logs `logger.error` and skips if the core hook is missing). `scale` is `1.0` because `final_B` already includes the LoRA strength.
  - Registers `model._lora_slots[resolved_name] = {"type": "awq_mod_delta"}` (so `has_slots` guards stay truthful and `set_lora_strength_v2` skips entries without `base_rank`).
  - Removed the `_lora_original_forward` restore and the `_is_modulation_layer` tagging from this branch, and removed the unreachable inner `if is_awq_w4a16 and is_modulation_layer:` in the `else` branch.
  - `apply_awq_mod` gating is unchanged: when `apply_awq_mod` is `False` (or `"auto"` without the override env var) `all_A` stays empty and modulation is skipped as before. Non-modulation AWQ modules keep using `_apply_lora_to_module` / `_awq_lora_forward` unchanged.
- `reset_lora_v2`:
  - Walks `model.named_modules()` and calls `clear_lora_deltas()` on every `img_mod` / `txt_mod` module that has it, **before and independent of `_lora_slots`**. On the empty-slots early return it also sets `model._lora_strength = 1.0`.
  - Adds an explicit `awq_mod_delta` branch in the slot loop.
- `patches/nunchaku_patch.py`:
  - `forward_with_manual_planar_injection` is deleted.
  - `apply_nunchaku_patch()` keeps `rotary_compat`, `lazy_fuse` (`fuse_to_svdquant_linear`), and `fast_disk_ok`, and returns `rotary_compat or lazy_fuse or fast_disk_ok`.

---

## 3. Bugs found during verification and fixed here

### 3.1 Bug 1: modulation deltas allocated on CPU crashed CPU-offload sampling

- **Observed failure (live ComfyUI via MCP)**: after migrating to `add_lora_delta`, running `NunchakuQwenImageDiTLoader` with `cpu_offload="enable"` and `NunchakuQwenImageLoraStackV3` failed during sampling with `RuntimeError: Expected all tensors to be on the same device, but got mat2 is on cpu, different from other tensors on cuda:0`.
- **Root cause**: `compose_loras_v2` built the modulation `final_A` / `final_B` with `target_device = module.qweight.device`. Under CPU offload, `qweight` is on CPU at composition time, so `lora_deltas` held CPU tensors. Core `AWQW4A16Linear.forward` computes `x_flat @ a.t() @ b.t()` without moving `a`/`b` to the compute device, and its input `x` is on CUDA. (The old planar path masked this by explicitly moving the result to `img_mod_params.device`.)
- **Fix**: `target_device = _get_compute_device()` (ComfyUI's compute device via `comfy.model_management.get_torch_device()`). Modulation `lora_deltas` now always live on the compute device, which is where the forward computation runs.

### 3.2 Bug 2: `lora_deltas` did not propagate into `CPUOffloadManager` buffers

- **Root cause**: `lora_deltas` is a plain Python list attribute on the layer (`self.lora_deltas = [...]`). Core `CPUOffloadManager` computes with ping-pong `buffer_blocks` for blocks that are offloaded (`get_block` returns `buffer_blocks[block_idx % 2]` when `block_idx >= num_blocks_on_gpu`), and loads blocks with `copy_params_into`, which copies **parameters, buffers, and `wtscale` only** (measured by reading `nunchaku/models/utils.py` and `nunchaku/utils.py`). `nn.Module.to(...)` does not move `lora_deltas` either. Without handling, an offloaded block executed in a `buffer_block` would run without the modulation deltas (or with stale deltas after recomposition).
- **Fix** (instance-scoped only, global classes never modified):
  - A helper `_ensure_offload_lora_deltas_hook(model)` wraps `load_block` on each `offload_manager` instance of the affected model. After the stock `load_block` finishes, it copies the list reference `lora_deltas` from `model.transformer_blocks[block_idx]` to `buffer_blocks[block_idx % len(buffers)]` for `img_mod` / `txt_mod` linear modules (per block index, not a shared block-0 value).
  - It also wraps `model.set_offload` on that model instance so that when `set_offload(True, ...)` creates a new `offload_manager`, the `load_block` wrapper is installed on the new manager as well.
  - Called from the end of `compose_loras_v2` and `reset_lora_v2`.
  - Only modulation attributes are touched; `copy_params_into`, `torch.compile`, and model weights are untouched.

---

## 4. Verification performed for v3.0.4

### 4.1 Static and core-hook checks

- `compile()` passed on the edited Python files; `git diff --check` clean; working tree clean at push time.
- `grep` checks: `forward_with_manual_planar_injection` has 0 matches in `patches/nunchaku_patch.py`; `planar` has 0 matches in `__init__.py`; `_nunchaku_lora_bundle` remains only inside `_apply_lora_to_module` / `_awq_lora_forward` (non-modulation AWQ path) and legacy attribute cleanup in `reset_lora_v2`.
- Kept helpers `_torch_device_fallback`, `_module_name`, `_is_stub_module`, `_safe_target_getattr` verified present in `patches/nunchaku_patch.py`.
- **`add_lora_delta` math (measured with real `AWQW4A16Linear` on CUDA)**: `y1` with `add_lora_delta(a, b, 1.0)` matched `y0 + (((x_flat.to(a.dtype) @ a.t()) @ b.t()) * scale).to(output.dtype)` **bitwise (`max abs diff 0.0`, `torch.equal` True)**. After `clear_lora_deltas()`, `m(x)` matched the original `y0` bitwise (`torch.equal` True).
- **Unconditional reset (synthetic container with `img_mod[1]` on CUDA)**: with `model._lora_slots = {}` (empty), `reset_lora_v2(model)` left `lora_deltas == []` and restored the exact base output (`True`).
- **Offload loop simulation with real `CPUOffloadManager` (4 dummy blocks carrying per-block `lora_deltas`)**:
  - Pass 1 (loop with `get_block` + `step`) produced per-block delta values `[1.0, 2.0, 3.0, 4.0]` — each block received its own delta.
  - After recomposition (clear + new deltas scaled by 0.1) **without** rebuilding `offload_manager`, Pass 2 produced `[0.1, 0.2, 0.3, 0.4]` — no stale deltas on `buffer_blocks`.
  - `set_offload(False)` -> `set_offload(True)` installed the hook on the re-created manager; `type(manager).load_block` remained the unmodified core method.

### 4.2 Live ComfyUI runs via ComfyUI MCP

Environment: ComfyUI 0.50.0, Python 3.14.11, PyTorch 2.16.0+cu135, NVIDIA GeForce RTX 5060 Ti, nunchaku 1.3.1.post2, transformers 5.27.1, `NunchakuQwenImageLoraStackV3` and `NunchakuQwenImageLoraLoader` registered via MCP `node_info`.

Startup check (Manager reboot):
- Startup log line: `Successfully applied Nunchaku/Z-Image compatibility patches (Z-Image lazy Linear fix, Z-Image fast_disk compat, apply_rotary_emb compat when needed).`
- `Applying Manual Planar Injection Monkey Patch ...` no longer appears; `planar` log lines: 0.
- `Nunchaku version: 1.3.1.post2` present; `[ERROR]` lines: 0.

Regression and functional runs:

| Run | Model / nodes | Settings | Result |
|---|---|---|---|
| Z-Image Turbo regression (run on final v3.0.4 code) | `NunchakuZImageDiTLoader` `svdq-fp4_r128-z-image-turbo.safetensors` + KSampler | 1024x1024, 8 steps, cfg 1.0, euler/simple, seed 42 | **success, 16.51 s**; image visually intact via `get_image` |
| Qwen Image + V3 (`apply_awq_mod=True`) | `nunchaku_qwen_image_2512_best_quality_fp4.safetensors` + `qwen_flat_color_v2.safetensors` strength 1.0 | 1024x1024, 10 steps, cfg 2.5, euler/simple, seed 42, DiT `cpu_offload="enable"` | First attempt before the device fix failed with `mat2 is on cpu`; after the fix **success, 38.39 s**, `Modulation Patched: 120` |
| Reset check after V3 | Same DiT `cpu_offload="enable"` + single `NunchakuQwenImageLoraLoader` | Same prompt/seed | **success, 54.23 s**, `Modulation Patched: 0` — prior modulation deltas cleared |

### 4.3 Offload vs non-offload control experiment (same process, seed 42, same prompt and LoRA settings)

Four runs were executed consecutively in one ComfyUI process; all four succeeded with `Layers Applied: 480`:

| Case | DiT `cpu_offload` | modulation | Prompt time | `Modulation Patched` |
|---|---|---|---|---|
| A | `disable` | ON (V3) | 421.47 s | 120 |
| B | `enable` | ON (V3) | 41.57 s | 120 |
| A' | `disable` | OFF (single loader) | 443.66 s | 0 |
| B' | `enable` | OFF (single loader) | 32.91 s | 0 |

Pixel differences (PIL `ImageChops` on decoded PNGs):

| Comparison | Mean abs diff (R, G, B) | Max diff | Share of pixels with L diff > 4 |
|---|---|---|---|
| modulation OFF: A' vs B' (offload baseline difference) | 7.87, 7.28, 6.98 | 222 | 56.41% |
| **modulation ON: A vs B** | **5.77, 7.79, 7.83** | 220 | **50.23%** |
| Non-offload: mod ON vs mod OFF | 5.86, 9.50, 10.55 | 216 | 57.27% |
| Offload: mod ON vs mod OFF | **10.36, 16.13, 17.80** | 222 | **67.73%** |

Reading of the numbers: the `A vs B` difference is the same scale (slightly smaller) as the `A' vs B'` modulation-OFF baseline difference, so it is not a modulation delta delivery defect. Modulation itself clearly acts under offload (`B` vs `B'` differs substantially). Both images were fetched with MCP `get_image` and visually inspected: normal illustrations, no artifacts.

### 4.4 Not verified / limits

- `CPUOffloadManager` hook behavior was verified with a real `CPUOffloadManager` in a synthetic block simulation and by end-to-end offload runs via MCP; the individual `buffer_blocks` tensor contents inside the live server were not separately dumped per block.
- `sm_90` hardware is not available on this machine (GPU is `sm_120`); unrelated to this release.
- Z-Image `NunchakuZImageTurboLoraStackV1` / `V4` pass `apply_awq_mod=False` and do not use the modulation path; LoRA stacks on Z-Image were not re-run in this release.

---

## 5. Requirements and installation

Unchanged from v3.0.3:

- **Manual installation of the unofficial nunchaku wheel is required.** Requirements: Python 3.13+, PyTorch 2.16.0+cu135 (CUDA 13.5), ComfyUI-nunchaku 1.2.0+.
- Wheels: [Hugging Face — ussoewwin/Nunchaku-Unofficial](https://huggingface.co/ussoewwin/Nunchaku-Unofficial) (v1.3.1.post2; four variants: Windows/Linux x Python 3.13/3.14).
- The full installation instructions are in the **How to install** section of [README.md](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/README.md) and [zhmd/README.md](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/zhmd/README.md).
- To update this node pack:

```bash
cd ComfyUI/custom_nodes/ComfyUI-QwenImageLoraLoader
git pull origin main
```

Then restart ComfyUI.

---

## 6. Links and references

- Full changelog: [`RELEASE_NOTES/changelog.md`](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/RELEASE_NOTES/changelog.md) / [`zhmd/changelogzh.md`](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/zhmd/changelogzh.md)
- Previous release notes (v3.0.3): [Release v3.0.3](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v3.0.3)
- Patch removal plan: [`md/NUNCHAKU_PATCH_REMOVAL_PLAN.md`](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/md/NUNCHAKU_PATCH_REMOVAL_PLAN.md)
- 中文版本说明: [zhmd/v3.0.4.md](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/zhmd/v3.0.4.md)
