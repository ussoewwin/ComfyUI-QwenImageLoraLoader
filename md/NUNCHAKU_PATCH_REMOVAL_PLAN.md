# Plan: removing obsolete Nunchaku and prestartup patches from ComfyUI-QwenImageLoraLoader

> **Status (updated 2026-12-30, at the v3.0.5 release)**:
> - **Sections 1-2 (completed work and measured baselines): APPLIED.** All line numbers for remaining items in Sections 3-6 were measured on the `prestartup_script.py` (`176` lines) and `patches/nunchaku_patch.py` (`418` lines) shipped in `v3.0.5`.
> - **Sections 3-6 (remaining patches and next candidates): PLAN ONLY (not implemented).** None of the remaining candidates in Sections 3-6 have been removed; each one runs only on explicit instruction.
>
> History: the first version of this plan was written at `3fd583b` (`2.7.3`) against `nunchaku` `1.3.1.post1`. Its core-library items were implemented in v3.0.0-v3.0.4, and the remaining `ImageProcessorKwargs` docstring patch (P1) was removed in `v3.0.5`. The sections below replace the earlier baseline and reflect the four patches that remain after v3.0.5.

## 1. Completed removals and migrations (v2.7.3 -> v3.0.5)

| Item from the original plan or later audits | Commit(s) | Release / tag | What was removed or changed | Status |
|---|---|---|---|---|
| `SVDQW4A4Linear.from_linear` lazy-Linear patch (`apply_svdqw4a4_lazy_linear_patch`, `_patched_svdqw4a4_from_linear`) | `d8813ba` | v3.0.0 | Removed from `patches/nunchaku_patch.py`; core `SVDQW4A4Linear.from_linear` runs unpatched | Released |
| `copy_params_into` safe CPU-offload patch (`apply_nunchaku_copy_params_patch`, `_safe_copy_params_into`) | `aae1dc9` | v3.0.1 | Removed from `patches/nunchaku_patch.py`; core `nunchaku.utils.copy_params_into` runs unpatched | Released |
| Qwen VL `CausalLM` docstring patch (`transformers_qwen_vl_docstring_patch.py`) | `f361c44` | v3.0.3 | Removed `patches/transformers_qwen_vl_docstring_patch.py` (248 lines) and its `prestartup_script.py` wiring (15 lines) | Released |
| Manual planar block-forward patch (`forward_with_manual_planar_injection`) and QwenImage modulation LoRA migration | `2689e6d` (tag HEAD `6605cfc9`) | v3.0.4 (annotated tag object `5cfdb1e4e528747fdb6b633965ce3337ce47feda`) | Removed the planar block forward replacement; modulation LoRA (`img_mod[1]` / `txt_mod[1]`) now uses core `AWQW4A16Linear.add_lora_delta` / `clear_lora_deltas` | Released |
| `ImageProcessorKwargs` `get_args_doc_from_source` wrapper + subprocess import probe (P1 in this plan) | `fe10089` | v3.0.5 | Deleted `patches/transformers_image_processor_kwargs_patch.py` (262 lines) and removed its `prestartup_script.py` wiring (22 lines: `_IP_KWARGS_PATCH_PATH` and the `try` block that loaded and applied it). `prestartup_script.py` went from 198 to 176 lines. | Released in v3.0.5 |

### 1.1 Verified result of the ImageProcessorKwargs removal (v3.0.5)

All runtime checks below were run on live ComfyUI `0.50.0` (Python `3.14.11`, PyTorch `2.16.0+cu135`, RTX 5060 Ti, `nunchaku` `1.3.1.post2`, `transformers` `5.27.1`).

- Static checks before deployment: `prestartup_script.py` `py_compile` passed with `PYTHONDONTWRITEBYTECODE=1`; 0 residual references to `ImageProcessorKwargs`, `IP_KWARGS`, `transformers_image_processor_kwargs` or `_ip_kwargs` in `prestartup_script.py`; CRLF preserved (176 CRLF lines, 0 bare LF); `git diff --check` clean. File changes in commit `fe10089`: 2 files changed, 284 deletions(-).
- Live deployment: `prestartup_script.py` synced as a file copy to live `custom_nodes/ComfyUI-QwenImageLoraLoader` keeping the live copy's existing LF EOL (text identical to the repo file, 176 LF lines, 0 CR); `live/patches/transformers_image_processor_kwargs_patch.py` deleted; 2 stale `.pyc` files for the removed module deleted from `live/patches/__pycache__`. Pre-edit live backups were saved outside the repository.
- Restart and startup log (`user/comfyui.log`, startup `2026-12-30 18:02:43`):
  - Restart was issued via ComfyUI-Manager `POST /manager/reboot` (`os.execv` re-exec, same cwd and environment). MCP `restart_comfyui` itself refuses to relaunch local processes on Windows by design and leaves the server running.
  - `Prestartup times for custom nodes` for `ComfyUI-QwenImageLoraLoader`: **`0.0 seconds`** (compared with **`17.5 seconds`** at the `14:47:45` startup before removal; ComfyUI-Manager's own prestartup entry was `4.4` s in the `18:02` startup).
  - Log lines containing `ImageProcessorKwargs`: **0** (previously the skip line `ImageProcessorKwargs docstring patch skipped ...` was printed on every start).
  - `apply_rotary_emb compat armed` still logs as expected because P2 was intentionally kept out of scope for this release.
  - `Traceback (most recent call last)` lines across the whole startup and verification run: **0**.
  - Node registration via `/object_info`: `NunchakuQwenImageLoraLoader`, `NunchakuQwenImageLoraStackV1`, `V2`, `V3`, `NunchakuZImageTurboLoraStackV1`, `NunchakuZImageTurboLoraStackV4` and `Krea2ControlNetLoraLoader` all present and registered.
- Live generation via ComfyUI MCP `enqueue_workflow` (`prompt_id` `802a41f1-170e-4f6c-9b41-5bd7b72eaf26`):
  - Graph source: the maintainer's Z-Image-Turbo workflow JSON file as saved after their own `ImpactSwitch` re-wiring fix (`ImpactSwitch` node removed from the positive prompt path, `ShowText` connected directly to `Text Concatenate`), 27 active nodes, `NunchakuZImageTurboLoraStackV4` with `lora_name_1 = zit\retro_scifi-90s_anime_style_Z_image_turbo.safetensors` at strength `1.0`.
  - Result: `status_str = success`, `completed = True`, execution wall time `48.96` s (`Prompt executed in 48.96 seconds`).
  - LoRA log lines: `Slot 1: ... APPLIED OK` and `Layers Applied: 150 (Attention/MLP)`, `Modulation Patched: 0 (AWQ add_lora_delta)`.
  - Output images visually inspected: correct 1990s anime cell-shading style of the LoRA with all prompt elements present (blonde woman, blue circular chest light, red roses, mechanical background).
  - Note on saved filename numbering: after the server restart the output counter restarted, so `HSWQSaveImage` wrote `ComfyUI_16590.png` over an older same-named file from earlier that day (standard workflow output behavior, not a manual file edit).

### 1.2 Where the migrated modulation path lives now (measured on `6605cfc9`, unchanged in v3.0.5)

- `nunchaku_code/lora_qwen.py:1634-1659` (`compose_loras_v2` application loop):
  - `:1634` `is_awq_w4a16` and `:1635` `is_modulation_layer` (`"img_mod" in resolved_name or "txt_mod" in resolved_name`).
  - `:1641-1653` modulation branch calls `mod.add_lora_delta(final_A, final_B, scale=1.0)` at `:1649` (strength is already baked into `final_B`) and logs an error and skips if `add_lora_delta` is missing (`:1650-1653`).
  - `:1655-1657` registers `model._lora_slots[resolved_name] = {"type": "awq_mod_delta"}`.
  - `:1660-1661` non-modulation layers still call `_apply_lora_to_module(module, final_A, final_B, resolved_name, model)`.
- `nunchaku_code/lora_qwen.py:1855-1938` (`reset_lora_v2`):
  - `:1859-1861` clears `clear_lora_deltas()` on every `img_mod`/`txt_mod` module that has the method, before the `_lora_slots` early-return guard (`:1863-1866`).
  - `:1925-1928` `module_type == "awq_mod_delta"` branch also calls `module.clear_lora_deltas()`.
- `_nunchaku_lora_bundle` and `module.forward = _awq_lora_forward` (`nunchaku_code/lora_qwen.py:1131`, `:1181`) remain only for the non-modulation `AWQW4A16Linear` fallback path and are part of the LoRA feature itself, not a compatibility patch to strip.

### 1.3 File sizes after v3.0.5

- `patches/nunchaku_patch.py`: 418 lines (CRLF), unchanged from v3.0.4.
- `prestartup_script.py`: 176 lines (CRLF in the repo, LF in the live file copy); it no longer references `ImageProcessorKwargs`.
- `patches/transformers_image_processor_kwargs_patch.py` and `patches/transformers_qwen_vl_docstring_patch.py`: **deleted**; `patches/` now contains only `nunchaku_patch.py`.
- `__init__.py`: 158 lines (CRLF) with `__version__ = "3.0.5"` in the release; calls `apply_nunchaku_patch()` at `:57` and logs on `:58-66` (log text still mentions `"Z-Image lazy Linear fix"` and `"apply_rotary_emb compat when needed"`).

## 2. Measured environment at v3.0.5 (2026-12-30)

| Item | Measured value |
|---|---|
| This node pack (repo) | `ussoewwin/ComfyUI-QwenImageLoraLoader`, release `v3.0.5` (`__init__.py:5` `__version__ = "3.0.5"`, `pyproject.toml` `version = "3.0.5"`) |
| Core library (embedded Python 3.14) | `nunchaku` `1.3.1.post2` (distribution `1.3.1.post2+cu13.5torch2.16`); `Requires-Dist` includes `transformers>=5.27.1` (verified via `importlib.metadata.requires("nunchaku")`) |
| `ComfyUI-nunchaku` plugin (live) | HEAD `3a8a3a8` (2026-08-29); plugin files referenced below were not modified by this repository (`models/zimage.py` mtime 2026-03-26, `model_patcher/zimage.py` and `models/qwenimage.py` mtime 2026-03-21) |
| ComfyUI | `0.50.0`; `comfy/ldm/qwen_image/model.py:58` exports native `apply_rotary_emb` |
| `transformers` | `5.27.1` (in `python_embeded`) |
| GPU / PyTorch | NVIDIA GeForce RTX 5060 Ti, torch `2.16.0+cu135` |

## 3. Inventory of remaining external patches (measured on v3.0.5)

There are **four** remaining patches applied to modules outside this package (`module.forward = _awq_lora_forward` in `lora_qwen.py` is internal LoRA application logic and is not counted):

| # | Patch | File and current lines | Call site(s) | Measured behavior on this host | Decision |
|---|---|---|---|---|---|
| P2 | Qwen `apply_rotary_emb` shim (`apply_rope1` alias + import finder) | `patches/nunchaku_patch.py`: constants `:16`, `:18`; patterns `:20-28`; helpers `_rotary_compat_disabled_by_env` .. `_install_rotary_alias` `:30-120`; `_RotaryAliasLoader` `:123-140`; `_RotaryCompatFinder` `:143-164`; `apply_qwen_image_apply_rotary_emb_compat` `:167-204` (together `:16`, `:18-204`); call inside `apply_nunchaku_patch` at `:412` and in return at `:418` | `prestartup_script.py:145`, `:157-165`, `:167-176` (prestartup) and `patches/nunchaku_patch.py:412` (package `__init__.py` import) | **No-op on this host, but still inserts a meta_path finder.** At prestartup it logs `apply_rotary_emb compat armed: alias applies when comfy.ldm.qwen_image.model is imported` and calls `sys.meta_path.insert(0, _RotaryCompatFinder())` (`:195`) - still observed at `18:02:46` on v3.0.5. When `comfy.ldm.qwen_image.model` is imported, `_install_rotary_alias` (`:99-103`) hits native `apply_rotary_emb` (`comfy/ldm/qwen_image/model.py:58`) and logs `apply_rotary_emb compat skipped: ComfyUI already exports apply_rotary_emb`. Plugin `models/qwenimage.py:26` imports `apply_rotary_emb` from `comfy.ldm.qwen_image.model` and succeeds natively. | **NEXT CANDIDATE** (remove only if dropping support for older ComfyUI builds that do not export `apply_rotary_emb` is accepted) |
| P3 | Z-Image `fuse_to_svdquant_linear` lazy-Linear replacement + retry timers | `patches/nunchaku_patch.py`: `_make_patched_fuse_to_svdquant_linear` `:218-253`, `apply_nunchaku_zimage_fuse_lazy_linear_patch` `:292-315`, `schedule_nunchaku_zimage_fuse_patch_retries` `:318-334`; call sites in `apply_nunchaku_patch` `:413`, `:415-416` | `__init__.py:57` -> `apply_nunchaku_patch()` (`:406-418`) | **Active, but bypassed on the standard `NunchakuZImageDiTLoader` path.** Startup log: `Patched fuse_to_svdquant_linear in ...custom_nodes\ComfyUI-nunchaku.models.zimage for ComfyUI lazy Linear.` Plugin `models/zimage.py:213` calls `fuse_to_svdquant_linear(orig_ff.w1, orig_ff.w3, **kwargs)` and raises `TypeError` at `:67-69` only when `"torch_dtype"` is absent from `kwargs` and `weight is None` (`:62-69`). In the `NunchakuZImageDiTLoader` path, `nodes/models/zimage.py:148` calls `model_config.get_model(patched_sd, "", torch_dtype=torch_dtype)` (`torch_dtype` is `bfloat16` or `float16`, `:139` / `:143`); `model_configs/zimage.py:50-75` forwards `**kwargs` to `patch_model` at `:71-73`, which passes `**kwargs` to `ComfyNunchakuZImageFeedForward` (`models/zimage.py:213`). `torch_dtype` therefore always reaches `fuse_to_svdquant_linear`, and the patched `weight is None` branch is not reached on this path. The retry timer (`:318-334`) starts a `threading.Timer` thread after `0.05` s and reschedules every `0.25` s up to 24 times until both `fuse` and `fast_disk` report patched. | **CANDIDATE AFTER P2** (separate commit, gated on a live Z-Image run via ComfyUI MCP) |
| P4 | `ZImageModelPatcher.__init__` `fast_disk` keyword wrapper | `patches/nunchaku_patch.py:337-403`; call site `:414`, checked in retry condition `:329` | `__init__.py:57` -> `apply_nunchaku_patch()` | **Active and required today.** Plugin `model_patcher/zimage.py:96` has signature `(self, model, load_device, offload_device, size=0, weight_inplace_update=False)` without `fast_disk`, and its `clone()` (`:108-119`) calls `ModelPatcher.clone(self)` at `:116`. ComfyUI 0.50 `comfy/model_patcher.py:448` calls `class_(..., weight_inplace_update=self.weight_inplace_update, fast_disk=self.fast_disk)`. Without P4, `model.clone()` raises `TypeError` (needed by `EasyCache`, LoRA stack nodes, and other `clone()` callers). Startup log confirms it applies: `Patched ZImageModelPatcher.__init__ for ComfyUI >= 0.38 fast_disk clone kwarg.` | **KEEP** (remove only after the plugin itself accepts `fast_disk` or overrides `clone`) |
| P5 | Source-encoding rescue for non-UTF-8 `.py` files | `prestartup_script.py:17-142` (hook `_install_source_encoding_rescue` wraps `SourceFileLoader.get_code` and `source_to_code`), installed at `:135-141` | Module top level (`prestartup_script.py:135-141`), prestartup only | Installs global import-loader wrappers (`get_code.__hswq_encoding_rescue__`, `source_to_code.__hswq_encoding_rescue__`). Wraps Python's source loader for all packages in the process, not just Nunchaku. Only runs decode fallback on `SyntaxError` containing `codec can't decode` / `unicode error`, and logs every rescued file. | **KEEP by default** (Nunchaku-independent; optional separate decision only on explicit instruction) |

`__init__.py` call site details (measured): `from .patches.nunchaku_patch import apply_nunchaku_patch` at `__init__.py:56`, `if apply_nunchaku_patch():` at `:57`, success log at `:58-61` (`:59` mentions `"Z-Image lazy Linear fix"`, `:60` mentions `"apply_rotary_emb compat when needed"`), failure warning at `:63-66` (`:64-65` mention `fuse_to_svdquant_linear` / `ZImageModelPatcher`).

## 4. Remaining removal plan (PLAN ONLY)

P2 and P3 are independent of each other: removing P2 does not change P3's targets, and removing P3 does not change P2's targets. Each candidate below is its own commit on explicit instruction.

### Candidate 1: Remove P2 (`apply_rotary_emb` shim)

#### C1.1 `patches/nunchaku_patch.py` deletions and edits

Delete (line numbers measured on v3.0.5):
- `_qwen_apply_rotary_emb_compat_applied` (`:16`)
- Everything from `_ROTARY_SHIM_TAG = ...` through the end of `apply_qwen_image_apply_rotary_emb_compat` (`:18-204`, inclusive). This removes all P2 helpers including `_find_nunchaku_qwenimage_py` (`os` usage) and `_NUNCHAKU_QWENIMAGE_APPLY_ROTARY_PATTERNS` (`re` usage).
- Unused imports left behind by P2 removal (verified on v3.0.5 line numbers): `re` (`:7`, used only at `:21` and `:25`) and `os` (`:6`, used only at `:31` and `:53-58`) are used exclusively inside the deleted P2 block, so remove `import os` and `import re`. Keep `inspect` (`:4`, used by `apply_nunchaku_zimage_fast_disk_patch` at `:383`). Verify remaining imports with `grep` after editing.
- Update `apply_nunchaku_patch()` (`:406-418`):
  - Docstring (`:407-410`) to describe only what remains after the edit (`fast_disk` compatibility, and `fuse_to_svdquant_linear` if P3 is still present).
  - Remove `rotary_compat = apply_qwen_image_apply_rotary_emb_compat()` (`:412`).
  - Change `return rotary_compat or lazy_fuse or fast_disk_ok` (`:418`) to `return lazy_fuse or fast_disk_ok` (or `return fast_disk_ok` once P3 is also removed).

**Do not delete shared helpers when removing only P2 (while P3 is kept):**
- `_torch_device_fallback` (`:207-215`) - used by `_make_patched_fuse_to_svdquant_linear` at `:241`.
- `_STUB_MODULE_PREFIXES` (`:256`), `_module_name` (`:259-265`), `_is_stub_module` (`:268-279`), `_safe_target_getattr` (`:282-289`) - used by P3 (`:297-306`) and P4 (`:364` and `:366`).

#### C1.2 `prestartup_script.py` deletions and edits

- Once P2 is removed, nothing loads files from `patches/` during prestartup.
- Delete `_PATCH_DIR` (`:144`), `_NUNCHAKU_PATCH_PATH` (`:145`), `_load_patch_module` (`:148-154`), `_patch_module` load (`:157-165`), and the rotary apply block (`:167-176`).
- Top docstring (`:1-6`, currently describes `apply_rotary_emb` injection): rewrite to describe only P5 (source-encoding rescue, kept by default).
- Imports: after the above deletion `importlib` (`:7`) and `importlib.util` (`:9`) have no remaining users in this file (`importlib.machinery` at `:8` is still used by P5). Remove `import importlib` and `import importlib.util` and verify with `grep`.
- After C1, `prestartup` runs only P5 and touches neither `sys.meta_path` nor `transformers` (the `apply_rotary_emb compat armed` line disappears from startup logs).

#### C1.3 `__init__.py` log text update

Update the log strings in `__init__.py:58-66` to drop `"apply_rotary_emb compat when needed"` (`:60`). Keep calling `apply_nunchaku_patch()` at `:57` while P3 or P4 remains.

### Candidate 2: Remove P3 (`fuse_to_svdquant_linear` lazy-Linear patch)

Run as its own commit so it can be reverted independently, gated on a live Z-Image run.

- Delete from `patches/nunchaku_patch.py`:
  - `_make_patched_fuse_to_svdquant_linear` (`:218-253`)
  - `apply_nunchaku_zimage_fuse_lazy_linear_patch` (`:292-315`)
  - `_torch_device_fallback` (`:207-215`) - its only remaining caller is `_make_patched_fuse_to_svdquant_linear` at `:241`
- Convert the retry helper to `fast_disk` only (`schedule_nunchaku_zimage_fuse_patch_retries` at `:318-334`):
  - Rename it to `schedule_nunchaku_zimage_fast_disk_patch_retries`.
  - Inside `try_once`, keep only `fast_disk_ok = apply_nunchaku_zimage_fast_disk_patch()` and retry until `fast_disk_ok` (`if fast_disk_ok: return`, retry while `attempt < 24`), removing the `fuse_ok` check and the `if fuse_ok: apply_nunchaku_zimage_fast_disk_patch()` nesting.
- In `apply_nunchaku_patch()` (`:406-418`):
  - Remove `lazy_fuse = apply_nunchaku_zimage_fuse_lazy_linear_patch()` (`:413`).
  - Change `if not lazy_fuse or not fast_disk_ok:` (`:415`) to `if not fast_disk_ok:` and call `schedule_nunchaku_zimage_fast_disk_patch_retries()` (`:416`).
  - Change `return lazy_fuse or fast_disk_ok` (or `return rotary_compat or lazy_fuse or fast_disk_ok` if P2 is still present) to drop `lazy_fuse`.
  - Update the docstring (`:407-410`) and `__init__.py:59` (`"Z-Image lazy Linear fix, "`) so only the remaining patches are mentioned.
- Keep `_STUB_MODULE_PREFIXES` / `_module_name` / `_is_stub_module` / `_safe_target_getattr`: P4 still uses `_is_stub_module` (`:364`) and `_safe_target_getattr` (`:366`), and `_is_stub_module` uses `_module_name`, which uses `_STUB_MODULE_PREFIXES`.

## 5. Non-goals for the remaining candidates

- Do **not** touch `nunchaku` core (`site-packages/nunchaku`) or the `ComfyUI-nunchaku` plugin (`custom_nodes/ComfyUI-nunchaku`).
- Do **not** remove P4 (`ZImageModelPatcher` `fast_disk` patch) while plugin `model_patcher/zimage.py:96` lacks `fast_disk`.
- Do **not** remove P5 (source-encoding rescue) unless explicitly instructed in a separate change.
- Do **not** remove the non-modulation `AWQW4A16Linear` LoRA application (`lora_qwen.py` `_awq_lora_forward`, `_nunchaku_lora_bundle`, `_lora_original_forward`, `awq_w4a16` reset branch).
- Do **not** touch `wrappers/qwenimage.py`, `wrappers/qwenimage_v2.py` or `wrappers/zimageturbo.py` loading via `spec_from_file_location` in `nodes/lora/*.py` (dynamic loading of this pack's own wrapper files, not an external monkey patch).

## 6. Verification plan for future candidates (run only on explicit instruction)

### 6.1 Static checks

1. `python -B -m py_compile` with `PYTHONDONTWRITEBYTECODE=1` on every changed `.py` (no `.pyc` in the repo).
2. `git diff --check` clean. Preserve each file's existing EOL style in the repo (`patches/nunchaku_patch.py`, `prestartup_script.py`, `__init__.py` are CRLF; `md/*.md` is LF).
3. `grep` checks:
   - Candidate 1: `apply_qwen_image_apply_rotary_emb_compat` and `_RotaryCompatFinder` have **0 matches** in `patches/nunchaku_patch.py` and `prestartup_script.py`. Kept patches (`apply_nunchaku_zimage_fuse_lazy_linear_patch` while P3 remains, `apply_nunchaku_zimage_fast_disk_patch`) and their helpers remain present.
   - Candidate 2: `fuse_to_svdquant_linear` and `lazy_fuse` have **0 matches** in `patches/nunchaku_patch.py` and `__init__.py` log strings; `apply_nunchaku_zimage_fast_disk_patch` and its helpers remain present.
4. Public repository text checks for any edited `.md` or release notes: English only, zero Japanese characters, zero local absolute paths, zero internal terms. Chinese text in `zhmd/` must contain no Japanese kana.

### 6.2 Live deployment and runtime checks (explicit instruction only)

- Live path: `custom_nodes/ComfyUI-QwenImageLoraLoader` is a file-copy deployment (not a git checkout). Sync only changed files and preserve each file's live EOL (currently LF for `prestartup_script.py`); back up pre-edit live files outside the repository. Never push from live or move git refs in live.
- Runtime tests: run models **only via ComfyUI MCP** (`source_comfyui_*` tools). Do not run custom model-forward scripts inside ComfyUI's process.
- ComfyUI restart on Windows: `source_comfyui_restart_comfyui` (action `restart`) refuses local relaunch on Windows by design. Restart via ComfyUI-Manager `POST /manager/reboot` with `Content-Type: application/json` (it re-execs `sys.executable` with `sys.argv` minus `--windows-standalone-build`, preserving cwd and environment); confirm `/system_stats` returns `0.50.0` before continuing.

**Candidate 1 acceptance checks:**
1. Startup log contains 0 `apply_rotary_emb compat armed` and 0 `apply_rotary_emb compat` lines; `comfy/ldm/qwen_image/model.py` `apply_rotary_emb` is native.
2. `Prestartup times for custom nodes` for this pack stays near `0.0` seconds (record the exact measured value).
3. QwenImage model loading (which uses `from comfy.ldm.qwen_image.model import ... apply_rotary_emb` in plugin `models/qwenimage.py:26`) and the maintainer's Z-Image workflow both run successfully via ComfyUI MCP, and `model.clone()` (through `EasyCache`) raises no `TypeError`.

**Candidate 2 acceptance checks:**
1. Startup log has no `Patched fuse_to_svdquant_linear` line and still has `Patched ZImageModelPatcher.__init__ for ComfyUI >= 0.38 fast_disk clone kwarg.`.
2. The Z-Image-Turbo workflow (`NunchakuZImageDiTLoader` + `NunchakuZImageTurboLoraStackV4` + `EasyCache`) runs end to end via ComfyUI MCP with no `TypeError` and `Layers Applied` matching the configured stack.
3. Version bump, changelog, tag, Release and push strictly on explicit instruction (do not write git signing settings into git config).
