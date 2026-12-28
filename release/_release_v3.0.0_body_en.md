<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/zhmd/v3.0.0.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

# v3.0.0 — Moving to the Unofficial Nunchaku 1.3.1+ Baseline and Removing Obsolete Patches in Stages

v3.0.0 is a **major release** that changes the foundation of this node pack. Until now, this pack worked around missing fixes in Nunchaku by overriding Nunchaku functions and block forwards with runtime monkey patches. That upstream project stopped updating, and an unofficial fork (`ussoewwin/nunchaku-unofficial`, published as nunchaku `1.3.1` and `1.3.1.post1`) now carries those fixes inside the library itself.

Starting with this release:

- **Nunchaku 1.3.1+ must be installed manually** from prebuilt wheels published on [Hugging Face](https://huggingface.co/ussoewwin/Nunchaku-Unofficial). Older upstream nunchaku releases are not the target environment anymore.
- The node pack **begins removing the compatibility monkey patches in stages**, starting with `SVDQW4A4Linear.from_linear` in this release.
- The support policy announced in the README takes effect as a hard requirement: **Python 3.13+ only**, **latest PyTorch only** (currently `torch 2.16.0+cu135` / CUDA 13.5), and **ComfyUI-nunchaku 1.2.0+**.
- The remaining patches (`copy_params_into`, manual planar LoRA injection, Z-Image `fuse_to_svdquant_linear`, `ZImageModelPatcher` `fast_disk`, `apply_rotary_emb` shim) are still in place and are documented, with removal/migration plans, in `md/NUNCHAKU_PATCH_REMOVAL_PLAN.md`.

> **Breaking change / action required before updating:** install the nunchaku `1.3.1` (or newer, currently `1.3.1.post1`) wheel matching your OS and Python version into the Python environment that runs ComfyUI **before** starting ComfyUI with this version of the node pack. Installation commands are in [Installation](#9-installation) below and in the "How to install" section at the top of the README.

---

## 1. Background and full history: how we got here

### 1.1 Why this pack carried Nunchaku monkey patches

The upstream Nunchaku library (`nunchux-ai/nunchaku`) and its ComfyUI plugin (`ComfyUI-nunchaku`) stopped receiving feature/maintenance releases (last upstream library release: v1.2.0, 2026-01-12), while ComfyUI itself continued evolving rapidly (lazy/deferred `Linear` under AIMDO, `ModelPatcher.clone()` passing new keywords such as `fast_disk`, `apply_rotary_emb` moved out of `comfy.ldm.qwen_image.model`, LoRA key mapping changes, etc.).

To keep Qwen Image and Z-Image-Turbo workflows running on current ComfyUI without asking users to hand-edit `site-packages` or pin an old ComfyUI, this pack accumulated runtime compatibility patches in `patches/nunchaku_patch.py` (applied on startup from `__init__.py`, plus prestartup wiring in `prestartup_script.py`). Over time it carried:

- **Manual planar LoRA injection** on `NunchakuQwenImageTransformerBlock.forward` (for AWQ modulation layers `img_mod[1]` / `txt_mod[1]`).
- **`SVDQW4A4Linear.from_linear` lazy-Linear patch** (added 2026-03-26, commit `34f4c78`, released in v2.4.3).
- **Z-Image `fuse_to_svdquant_linear` lazy-Linear patch with retry timer** (same commit `34f4c78`).
- **`ZImageModelPatcher.__init__` `fast_disk` compatibility wrapper** (for ComfyUI >= 0.38).
- **`copy_params_into` `wtscale` hardening patch** (for CPU offload buffer recycling).
- **`apply_rotary_emb` compatibility shim** (for older ComfyUI versions that removed the symbol while the plugin still imported it).

### 1.2 Why monkey patches are no longer acceptable as the permanent design

Monkey patches hide core behavior rather than fixing it:

- Once the core library implements a proper fix, keeping a monkey patch **overrides the fixed core function and hides its behavior**.
- Patches that scan `sys.modules` and replace `forward` methods are sensitive to **import order**: depending on which module happens to be loaded first, the patch can land on the wrong class and break unrelated workflows. v2.7.3 itself had to ship a defensive fix because a stub module registered by another pack in `sys.modules` (`xformers._C_flashattention`, whose `__getattr__` raises `ImportError`) aborted the whole patch pass with `_C_flashattention unavailable`.
- Maintenance cost grows with every upstream and ComfyUI update because two divergent implementations of the same function must be kept in sync.

The README notice added on 2026-12-27 (`ae68c66`, `8b55f82`, `8bf4190`, `6897571`, `4e7286e`, `c63b053`, `3fd583b`) formalized the policy:

1. Patches were workarounds; fixes properly belong in the Nunchaku library itself.
2. Since upstream updates cannot be expected, the library is developed independently first, and **the patches are removed in stages**.
3. Only **Python 3.13+** and only the **latest PyTorch** are supported.
4. The unofficial nunchaku library is published on [Hugging Face](https://huggingface.co/ussoewwin/Nunchaku-Unofficial).
5. If official upstream updates ever resume, this project promises to merge back into the official upstream and maintain consistency across the project as a whole.

### 1.3 What nunchaku 1.3.1 and 1.3.1.post1 absorbed from our patches

The unofficial fork `ussoewwin/nunchaku-unofficial` moved the fixes out of downstream monkey patches and into the core library:

- **v1.3.1 (`0e31e86`, 2026-12-26)**:
  - `SVDQW4A4Linear.from_linear` rewritten to branch on `if "torch_dtype" in kwargs:` first instead of `kwargs.pop("torch_dtype", linear.weight.dtype)`, and to resolve `device` via `if "device" in kwargs:` without touching `linear.weight.device` when `weight` is `None`.
  - Initial `TypeError` on `weight is None` without `torch_dtype`, and `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")` fallback.
- **v1.3.1 complete (`56d7d93`, 2026-12-26)**:
  - `from_linear` changed further so that `weight is None` with omitted `torch_dtype` falls back to `torch.bfloat16` instead of raising, and `device` when `weight is None` is `torch.device("cuda", torch.cuda.current_device())` if CUDA is available else `torch.device("cpu")`.
  - `copy_params_into` hardened: name-matched parameter and buffer copying with positional fallback, plus `wtscale` synchronization and reset (`1.0` for `nvfp4`, `None` otherwise) guarded by `hasattr` instead of assertions.
  - `AWQW4A16Linear` gained `lora_deltas` accumulation in `forward` (`nunchaku/models/linear.py:389-399`) together with `add_lora_delta` (`:401-414`) and `clear_lora_deltas` (`:416-418`) hooks.
- **v1.3.1.post1 (tag `v1.3.1.post1` at `0e9be47`, wheels published 2026-12-27)**:
  - Cleaned legacy dependency shims and aligned the library with a latest-only stack: `requires-python >=3.13`, `torch>=2.16`, `diffusers>=0.43`, `transformers>=5.27.1`.
  - Prebuilt wheels for Windows and Linux, Python 3.13 and 3.14, all built on **CUDA 13.5 / PyTorch 2.16.0+cu135** and containing kernels for **8 GPU generations** (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_120a`, `sm_121a` — verified 200 ELF entries total via `cuobjdump --list-elf`, 24 unit tests and GPU AWQ smoke tests passing).

---

## 2. Deep dive: the removed `SVDQW4A4Linear.from_linear` patch (why it existed, and why it is removed now)

### 2.1 What problem the patch was created to solve (v2.4.3, 2026-03-26)

The patch was introduced in commit `34f4c78` ("fix: Nunchaku SVDQ lazy-Linear patches and docs", released in **v2.4.3**). Its full design document is still in this repository at `md/ZIMAGE_SVDQ_LAZY_LINEAR_AND_POP_DEFAULT_FIX.md`, with the v2.4.3 release notes in `RELEASE_NOTES/v2.4.3.md`.

At that time, users loading a Nunchaku-quantized **Z-Image** model through the official `ComfyUI-nunchaku` plugin hit:

```text
AttributeError: 'NoneType' object has no attribute 'dtype'
```

Representative call path recorded in the v2.4.3 documentation:

```text
ComfyUI-nunchaku/nodes/models/zimage.py  load_model
  -> model_configs/zimage.py  get_model
    -> models/zimage.py  patch_model
      -> ComfyNunchakuZImageAttention.__init__
        -> SVDQW4A4Linear.from_linear(orig_attn.qkv, **kwargs)
          -> nunchaku/models/linear.py: torch_dtype = kwargs.pop("torch_dtype", linear.weight.dtype)
                                                                    ^^^^^^^^^^^^^^^^^^^
AttributeError: 'NoneType' object has no attribute 'dtype'
```

The root cause had **two layers**:

- **Layer A — Python `dict.pop` semantics**: `kwargs.pop("torch_dtype", linear.weight.dtype)` always evaluates its default argument expression before calling `pop`. Even when the caller passed `torch_dtype=` correctly, `linear.weight.dtype` was still evaluated, so `weight is None` crashed anyway.
- **Layer B — ComfyUI deferred ("lazy") Linear ordering**: on Windows with ComfyUI's **AIMDO (memory optimization / DynamicVRAM)** enabled, `comfy/ops.py` `disable_weight_init.Linear` intentionally sets `self.weight = None` (and `self.bias = None`) at construction to avoid reserving large dummy weight allocations and spiking commit charge on Windows; real weights are assigned later during `_load_from_state_dict`. `ComfyUI-nunchaku` runs `patch_model` (replacing Attention and FeedForward layers with SVDQ layers) **before** `load_model_weights` fills the weights. Therefore `linear.weight` is legitimately `None` at the moment `from_linear` is called.

In the same commit, `fuse_to_svdquant_linear` (FF w1/w3 fusion in plugin `models/zimage.py`) had the same fragility and received its own patch, because fixing attention alone still failed on FF in the next block.

### 2.2 How the old patch worked

`_patched_svdqw4a4_from_linear` (bound as `classmethod` onto `SVDQW4A4Linear.from_linear` by `apply_svdqw4a4_lazy_linear_patch()`):

1. Branched on `"torch_dtype" in kwargs` first, avoiding `pop`'s eager default evaluation.
2. If `linear.weight` was `None` and `torch_dtype` was **not** passed, raised an explicit `TypeError("SVDQW4A4Linear.from_linear: linear.weight is None; pass torch_dtype= (ComfyUI lazy Linear before state dict load).")` — a deliberate "loud failure over silent breakage" choice.
3. Resolved `device` from `"device" in kwargs`, else `linear.weight.device`, else `_torch_device_fallback()` (which queried `comfy.model_management.get_torch_device()` and fell back to `cuda`/`cpu` on failure).

The original document's own maintenance section (§4.3) stated explicitly that once upstream release notes/issues report the lazy Linear fix, this patch should be re-evaluated and removed after cleaning its call sites and flags.

### 2.3 Why the old patch had become harmful under nunchaku 1.3.1.post1

Nunchaku 1.3.1 / 1.3.1.post1 now ships the fix in core (`nunchaku/models/linear.py:136-172`). Keeping our monkey patch:

- **Overwrote `SVDQW4A4Linear.from_linear` at startup on every environment**, regardless of nunchaku version (guarded only by our own `_svdq_from_linear_patched` boolean).
- **Hid core's `torch.bfloat16` fallback**: under `1.3.1.post1` core, `weight is None` with omitted `torch_dtype` succeeds by using `bfloat16`; with our patch still active it raised `TypeError`.
- **Differed in device fallback**: our patch used `_torch_device_fallback()` (`comfy.model_management.get_torch_device()`), whereas core uses `torch.device("cuda", torch.cuda.current_device())` (or CPU when CUDA is unavailable).

Because core now covers the exact path our patch was written to protect (the Z-Image loader passes `torch_dtype` explicitly and `weight` is `None` under AIMDO), the override is obsolete.

### 2.4 Exact code changes made in this removal

Changed files: `patches/nunchaku_patch.py` and `__init__.py` only (`+3 / -56` lines; committed as `d8813ba` "Remove SVDQW4A4Linear.from_linear lazy-Linear patch (core 1.3.1.post1)").

Removed from `patches/nunchaku_patch.py` (line numbers at baseline `3fd583b`, before removal):

| Item | Baseline lines | Disposition |
|---|---|---|
| Module flag `_svdq_from_linear_patched: bool = False` | `:14` | Removed |
| `_patched_svdqw4a4_from_linear(cls, linear, **kwargs)` | `:220-251` | Removed |
| `apply_svdqw4a4_lazy_linear_patch() -> bool` | `:292-306` | Removed |
| Call `lazy_from = apply_svdqw4a4_lazy_linear_patch()` inside `apply_nunchaku_patch()` | `:623` | Removed |
| `lazy_from` term in `return planar_ok or lazy_from or rotary_compat or copy_params_ok or fast_disk_ok` | `:661` | Removed (now `return planar_ok or rotary_compat or copy_params_ok or fast_disk_ok`) |
| `apply_nunchaku_patch()` docstring | `:619` | Updated: `LoRA planar injection + Z-Image lazy Linear fix + safe copy_params_into` (removed general `lazy Linear fixes`) |

Changed in `__init__.py` (`:58-61`):

- Startup success log message updated from `"Z-Image/SVDQ lazy Linear compat when ComfyUI defers Linear weights"` to `"Z-Image lazy Linear compat when ComfyUI defers Linear weights"` so the log no longer claims SVDQ `from_linear` patching.

Preserved on purpose (not touched):

- `_torch_device_fallback()` (`:209-217` before removal, `:208` after) — still called inside `_make_patched_fuse_to_svdquant_linear` for the Z-Image `fuse_to_svdquant_linear` patch, which **is kept**.
- `_STUB_MODULE_PREFIXES`, `_module_name`, `_is_stub_module`, `_safe_target_getattr` — still used by the kept Z-Image fuse and `fast_disk` scans.
- All other patches (Z-Image fuse, `fast_disk`, `copy_params_into`, planar injection, rotary shim) and `prestartup_script.py`.

---

## 3. Complete patch inventory: what is removed now vs what is still kept and planned

`md/NUNCHAKU_PATCH_REMOVAL_PLAN.md` (269 lines, 27,206 bytes, added in commit `eff014e`) records the full measured audit of every patch in `patches/nunchaku_patch.py` against nunchaku `1.3.1.post1` and the plugin `ComfyUI-nunchaku` at `3a8a3a8`. Summary:

| Patch / target | Status in v3.0.0 | Why |
|---|---|---|
| `SVDQW4A4Linear.from_linear` override | **Removed in this release** | Core `1.3.1.post1` implements the lazy-Linear fix (`linear.py:136-172`); our override hid core's `bfloat16` fallback. |
| `apply_nunchaku_copy_params_patch` / `_safe_copy_params_into` | **Kept now; removal planned (can be removed alone)** | Core `nunchaku/utils.py:336-387` already performs name-matched parameter/buffer/module copying and `wtscale` reset (`1.0` for `nvfp4`, else `None`). Minor measured difference: positional fallback writes `md.wtscale` only when `hasattr(md, "wtscale")` in core. |
| `forward_with_manual_planar_injection` (Qwen LoRA planar forward) | **Kept now; removal planned together with core LoRA hook migration** | Superseded by `AWQW4A16Linear.add_lora_delta` / `clear_lora_deltas` (`linear.py:389-418`). Must be wired **before** removing the planar patch (see Section 4). |
| `apply_nunchaku_zimage_fuse_lazy_linear_patch` + `_make_patched_fuse_to_svdquant_linear` + retry timer | **Kept** | Patches `fuse_to_svdquant_linear` in `ComfyUI-nunchaku` plugin `models/zimage.py:42` — **0 matches in nunchaku core** (measured). Core does not provide it. |
| `apply_nunchaku_zimage_fast_disk_patch` | **Kept** | Plugin `model_patcher/zimage.py` `ZImageModelPatcher.__init__` (`:96`) does not accept `fast_disk`, while ComfyUI 0.50 `ModelPatcher.clone()` passes `fast_disk=` (`comfy/model_patcher.py:448`). Core does not cover this. |
| `apply_qwen_image_apply_rotary_emb_compat` (rotary shim) | **Kept by default** | ComfyUI 0.50 exports native `apply_rotary_emb` (`comfy/ldm/qwen_image/model.py:58`), so the shim is a no-op on this host. Removing it is optional and requires removing both call sites (`prestartup_script.py:204-213` and `patches/nunchaku_patch.py:622`) together. |

### 3.1 Known issue in the kept planar patch (measured on this live host)

This release intentionally did **not** remove the planar patch yet, because removing it without migrating modulation LoRA first would break modulation LoRA completely. For transparency, here is what was measured on the live ComfyUI startup during this release's verification:

`apply_nunchaku_patch()` first tries `from nunchaku.models.qwenimage import NunchakuQwenImageTransformerBlock` (which does not exist in core — `ImportError` is swallowed) and then scans `sys.modules` for the first module with `"qwenimage"` in its name that has `NunchakuQwenImageTransformerBlock`, breaking on the first match.

On the live ComfyUI 0.50.0 startup log for this release, it logged:

```text
[INFO] Found NunchakuQwenImageTransformerBlock in nunchaku.models.transformers.transformer_qwenimage
[INFO] Applying Manual Planar Injection Monkey Patch to NunchakuQwenImageTransformerBlock
```

This means the planar patch landed on the **core** block class (`nunchaku.models.transformers.transformer_qwenimage`) — the "Order B" case described in `md/NUNCHAKU_PATCH_REMOVAL_PLAN.md` §2.1:

- Core `NunchakuQwenImageTransformer2DModel.forward` calls block `forward` with `joint_attention_kwargs=` and `modulate_index=` (`nunchaku/models/transformers/transformer_qwenimage.py:580-581`), which `forward_with_manual_planar_injection` does **not** accept (`TypeError` risk on the core model path).
- Meanwhile the plugin block (`ComfyUI-nunchaku` `models/qwenimage.py`) is left unpatched, so the planar modulation LoRA injection does not reach plugin Qwen blocks in this import order.
- Even in Order A (when the planar patch lands on the plugin block), `lora_qwen.py:1648` sets `mod._nunchaku_lora_bundle` without registering a `_lora_slots` entry (`_lora_slots` is only written inside `_apply_lora_to_module` at `:1183-1186`, `:1227-1243`). `reset_lora_v2` iterates `_lora_slots`, so **modulation LoRA cannot be cleared by reset and sticks/accumulates across LoRA switches** in Order A.

This is precisely why the removal plan migrates modulation LoRA to core's `AWQW4A16Linear` hooks first.

---

## 4. Planned next steps (documented, not implemented in v3.0.0)

These items are described in `md/NUNCHAKU_PATCH_REMOVAL_PLAN.md` and are **not part of v3.0.0's code changes**:

1. **Remove `copy_params_into` patch** (independent removal once instructed; core `nunchaku/utils.py:336-387` already handles `wtscale` and name-matched copying).
2. **Migrate QwenImage modulation LoRA to `AWQW4A16Linear.add_lora_delta` before removing planar injection**:
   - In `nunchaku_code/lora_qwen.py` (`:1640-1658` modulation branch): replace `mod._nunchaku_lora_bundle = (final_A, final_B)` with `mod.add_lora_delta(final_A, final_B, scale=1.0)` (scale is `1.0` because LoRA strength is already baked into `all_B_scaled` at `:1585`), and register `model._lora_slots[resolved_name] = {"type": "awq_mod_delta"}` so wrapper `has_slots` guards work.
   - In `reset_lora_v2` (`:1799-1868`): clear `clear_lora_deltas()` on all `img_mod`/`txt_mod` submodules **before** the `_lora_slots` empty early return (`:1801`), so core deltas are always cleared even if `_lora_slots` is empty.
   - Keep `_apply_lora_to_module` / `_awq_lora_forward` (`:1093-1263` / `:1131-1177`) for the non-modulation AWQ path (`:1660`); they are not removed.
   - Then remove `forward_with_manual_planar_injection` and the planar block in `apply_nunchaku_patch()`, and update `__init__.py` log text accordingly.

---

## 5. Documentation and repository changes included in v3.0.0

All commits on `main` from the `v2.7.3` tag (`9f8f879`) to this release (`78e351e` and release notes):

- `c847f8c` Add GitHub Sponsors funding link (`.github/FUNDING.yml`).
- `ae68c66` Remove outdated major update notices from README.
- `8b55f82` Document unofficial nunchaku v1.3.1 release and Python 3.13+ requirement.
- `8bf4190` Rewrite README notice to explain phased patch removal and Python 3.13+ requirement.
- `6897571` Emphasize README notice with emoji headings and bold bullet list.
- `4e7286e` Mirror README notice in Chinese and add Hugging Face link and re-merge promise.
- `ca56470` Bump Nunchaku requirement to 1.3.1+ in README (feature text now says "Requires Nunchaku 1.3.1+ and ComfyUI-Nunchaku 1.2.0+ for v4 functionality").
- `c63b053` Document latest-PyTorch-only support policy in README.
- `3fd583b` Remove fixed v1.3.1 wording from README notices (so the notice applies to the 1.3.1+ line, including 1.3.1.post1, rather than only a single fixed patch version).
- `eff014e` Add `md/NUNCHAKU_PATCH_REMOVAL_PLAN.md` (full inventory and migration plan, measured against nunchaku 1.3.1.post1).
- `d8813ba` Remove `SVDQW4A4Linear.from_linear` lazy-Linear patch (`patches/nunchaku_patch.py` + `__init__.py`, +3/-56 lines).
- `d5c121e` and `902f9d6` Add and compact the **How to install** section in both `README.md` (English) and `zhmd/README.md` (Chinese) at the top of the READMEs (right below the IMPORTANT notice). The compact version uses a 4-row wheel filename table plus two `<wheel>` template commands.
- `78e351e` Add v3.0.0 entry to `RELEASE_NOTES/changelog.md` and `zhmd/changelogzh.md`.

Total tracked diff since `v2.7.3` (`9f8f879`) excluding release notes: `__init__.py` (log text + version metadata from 2.7.3 bump), `patches/nunchaku_patch.py` (from_linear removal), `README.md`, `zhmd/README.md`, `RELEASE_NOTES/changelog.md`, `zhmd/changelogzh.md`, `md/NUNCHAKU_PATCH_REMOVAL_PLAN.md`, `.github/FUNDING.yml`, `pyproject.toml` (2.7.3 metadata).

Note on metadata in this tag: `__version__` (`__init__.py`) and `pyproject.toml` `version` are still `2.7.3`, and `pyproject.toml` `requires-python` still reads `>=3.10, <3.13`; no version-bump or metadata-edit commit was instructed or included in this tag. The effective runtime requirement for the unofficial nunchaku 1.3.1+ line is **Python 3.13+** and **PyTorch 2.16.0+cu135** as stated above.

---

## 6. Behavior changes for users

| Scenario | Before (v2.7.3 + old nunchaku / 1.3.1.post1 with old patches) | v3.0.0 |
|---|---|---|
| nunchaku library required | Upstream nunchaku (patched at runtime by this pack) | **Manual install of unofficial nunchaku 1.3.1+ (v1.3.1.post1 wheel)** |
| Minimum Python | Previously older versions tolerated for this pack; nunchaku now needs 3.13+ | **Python 3.13+** (wheels for 3.13 and 3.14) |
| PyTorch / CUDA | Older PyTorch tolerated via shims | **PyTorch 2.16.0+cu135 / CUDA 13.5** |
| `SVDQW4A4Linear.from_linear` at runtime | Always overridden by `_patched_svdqw4a4_from_linear`; raises `TypeError` if `weight is None` and `torch_dtype` omitted | Core `1.3.1.post1` runs directly: honors `torch_dtype`/`device` kwargs, falls back to `bfloat16` dtype when `weight is None` |
| Z-Image model load with ComfyUI lazy `Linear` (`weight=None`) | Relied on both `from_linear` and `fuse` patches | `from_linear` now handled by core; `fuse` lazy-Linear patch still active from this pack |
| `copy_params_into`, planar Qwen LoRA, `fast_disk`, rotary | Handled by this pack's patches | Unchanged in this release (still handled by this pack's kept patches) |
| AMD / ROCm | nunchaku-dependent nodes disabled when `nunchaku` cannot be imported; Krea2 nodes still register | Unchanged |

---

## 7. Verification performed before tagging

All checks were run on the release candidate code (`d8813ba` content for code files, same `patches/nunchaku_patch.py` and `__init__.py` as this tag) on the live Windows environment, without modifying `site-packages` or the plugin.

Environment measured:

- ComfyUI `0.50.0` (frontend `1.62.3`), Python `3.14.11`, PyTorch `2.16.0+cu135`
- GPU: NVIDIA GeForce RTX 5060 Ti (`cuda:0`, 16 GB, DynamicVRAM / comfy-aimdo `0.6.2` enabled — startup log `DynamicVRAM support detected and enabled`, so `disable_weight_init.Linear` creates layers with `weight = None`)
- Plugin `ComfyUI-nunchaku`: `1.2.1` (`3a8a3a8`)
- Core library: nunchaku `1.3.1.post1` (`python_embeded` site-packages)

Static checks:

- Changed files only `__init__.py` and `patches/nunchaku_patch.py` (`git diff --stat`: 2 files, `+3` / `-56`); `git diff --check` clean; CRLF line endings preserved; `compile()` syntax check passed.
- Grep for removed symbols (`apply_svdqw4a4_lazy_linear_patch`, `_patched_svdqw4a4_from_linear`, `_svdq_from_linear_patched`, `lazy_from`) across tracked `.py` files: **0 matches**.
- Repository file and live `custom_nodes` file SHA-256 matched exactly after copying the two changed files to the live pack.

Runtime verification (via ComfyUI MCP, on production ComfyUI):

1. **Startup after reload**:
   - Logged `Successfully applied Nunchaku monkey patches (Qwen LoRA planar injection; Z-Image lazy Linear compat when ComfyUI defers Linear weights).`
   - `Patched SVDQW4A4Linear.from_linear ...` line is **absent**.
   - Kept patches confirmed active in startup log: `Patched fuse_to_svdquant_linear ... for ComfyUI lazy Linear`, `Found ZImageModelPatcher ... for fast_disk compat`, `Patched nunchaku.copy_params_into ...`.
   - Node registration intact (`NunchakuQwenImageLoraLoader` and the V1/V2/V3/V4 stacks and `NunchakuQwenImageDiffsynthControlnet` all present in `/object_info`).
   - `/internal/logs` `Recent errors: none`; `Error` keyword matches in post-startup logs: 0.
2. **Z-Image DiT model load probe** (`NunchakuZImageDiTLoader` with `svdq-fp4_r128-z-image-turbo.safetensors` wired to `PreviewAny`):
   - Status `success` / `Completed: true`, duration **10.04 s**.
   - Returned `ZImageModelPatcher` object; log line `unet_dtype: torch.bfloat16, manual_cast_dtype: None, svdq_linear_dtype: torch.bfloat16` (confirms `SVDQW4A4Linear` layers built with `torch.bfloat16`, matching the old patch's dtype for the `torch_dtype`-provided path).
3. **Full text-to-image generation (Z-Image Turbo end-to-end)**:
   - Nodes: `NunchakuZImageDiTLoader` (`svdq-fp4_r128-z-image-turbo.safetensors`) + `CLIPLoader` (`qwen3_4b_abliterated_hswq_convrot_int8.safetensors`, `type="lumina2"` -> resolves to `z_image` text encoder) + `CLIPTextEncode` + `KSampler` + `VAELoader` (`zImageBase_vae.safetensors`) + `VAEDecode` + `SaveImage`.
   - Settings: **1024x1024**, **8 steps** (Z-Image Turbo default), **cfg 1.0**, **euler / simple**, **seed 42**.
   - Result: status `success`, duration **19.68 s**, output `zimage_from_linear_removal_test_00001_.png`.
   - Visual inspection of the decoded image: normal photographic output of a tabby cat sitting on a wooden table matching the prompt, natural lighting and fur detail, **no quantization artifacts** (no black crush, white blow-out, grey washout, color inversion or noise breakdown).
   - Scope of verification: Z-Image load + inference. QwenImage planar LoRA and `copy_params_into` were not modified in this release and were not the target of this Z-Image run.

---

## 8. Patch call paths measured (reference)

Where `SVDQW4A4Linear.from_linear` is actually called in the current plugin (`ComfyUI-nunchaku`):

- `models/zimage.py:146` — `self.qkv = SVDQW4A4Linear.from_linear(orig_attn.qkv, **kwargs)`
- `models/zimage.py:148` — `self.out = SVDQW4A4Linear.from_linear(orig_attn.out, **kwargs)`
- `models/zimage.py:214` — `self.w2 = SVDQW4A4Linear.from_linear(orig_ff.w2, **kwargs)`

Call chain for `NunchakuZImageDiTLoader` (`nodes/models/zimage.py`): `_load` sets `torch_dtype = torch.bfloat16` on non-Turing GPUs (or `torch.float16` on Turing), passes it to `model_config.get_model(patched_sd, "", torch_dtype=torch_dtype)` (`model_configs/zimage.py:68`), which passes it to `patch_model(...)` (`:73`), which forwards `**kwargs` into the SVDQ wrappers. Because `torch_dtype` is in kwargs, core `from_linear` (`linear.py:152-153`) uses it directly without touching `linear.weight`. Device when `weight is None` and no `device` kwarg is `torch.device("cuda", torch.cuda.current_device())` (`linear.py:164`).

---

## 9. Installation

> **Manual installation of the unofficial nunchaku 1.3.1 wheel is required.** Requirements: Python 3.13+, PyTorch 2.16.0+cu135 (CUDA 13.5). Wheels: [Hugging Face](https://huggingface.co/ussoewwin/Nunchaku-Unofficial) (v1.3.1.post1).

| OS | Python | Wheel |
|---|---|---|
| Windows | 3.14 | `nunchaku-1.3.1.post1+cu13.5torch2.16-cp314-cp314-win_amd64.whl` |
| Windows | 3.13 | `nunchaku-1.3.1.post1+cu13.5torch2.16-cp313-cp313-win_amd64.whl` |
| Linux | 3.14 | `nunchaku-1.3.1.post1+cu13.5torch2.16-cp314-cp314-linux_x86_64.whl` |
| Linux | 3.13 | `nunchaku-1.3.1.post1+cu13.5torch2.16-cp313-cp313-linux_x86_64.whl` |

Install the selected wheel (replace `<wheel>` with its filename; Windows portable = `bat`, Linux or venv = `bash`):

```bat
.\python_embeded\python.exe -m pip install https://huggingface.co/ussoewwin/Nunchaku-Unofficial/resolve/main/<wheel>
```

```bash
pip install https://huggingface.co/ussoewwin/Nunchaku-Unofficial/resolve/main/<wheel>
```

Example for ComfyUI portable on Windows with Python 3.14:

```bat
.\python_embeded\python.exe -m pip install https://huggingface.co/ussoewwin/Nunchaku-Unofficial/resolve/main/nunchaku-1.3.1.post1+cu13.5torch2.16-cp314-cp314-win_amd64.whl
```

Then install [ComfyUI-nunchaku](https://github.com/nunchux-ai/ComfyUI-nunchaku) 1.2.0+ and update this node pack, and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes/ComfyUI-QwenImageLoraLoader
git pull origin main
```

To verify the installed nunchaku version in your environment after installation:

```bat
.\python_embeded\python.exe -c "from nunchaku.__version__ import __version__; print(__version__)"
```

Expected output: `1.3.1.post1` (or newer 1.3.1+).

---

## 10. Links and references

- Unofficial nunchaku fork repository: [ussoewwin/nunchaku-unofficial](https://github.com/ussoewwin/nunchaku-unofficial)
- Prebuilt wheels (Hugging Face): [ussoewwin/Nunchaku-Unofficial](https://huggingface.co/ussoewwin/Nunchaku-Unofficial)
- Core library update plan (fork): [`md/CORE_PYLIB_UPDATE_PLAN_2026-12-13.md`](https://github.com/ussoewwin/nunchaku-unofficial/blob/main/md/CORE_PYLIB_UPDATE_PLAN_2026-12-13.md)
- Patch removal plan (this repository): [`md/NUNCHAKU_PATCH_REMOVAL_PLAN.md`](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/md/NUNCHAKU_PATCH_REMOVAL_PLAN.md)
- Original lazy-Linear design note (v2.4.3): [`md/ZIMAGE_SVDQ_LAZY_LINEAR_AND_POP_DEFAULT_FIX.md`](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/md/ZIMAGE_SVDQ_LAZY_LINEAR_AND_POP_DEFAULT_FIX.md)
- Changelog: [`RELEASE_NOTES/changelog.md`](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/RELEASE_NOTES/changelog.md)
- 中文版本说明: [zhmd/v3.0.0.md](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/zhmd/v3.0.0.md)
