<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/zhmd/v3.0.5.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

# v3.0.5 - Removing the ImageProcessorKwargs Docstring Patch (supported minimum transformers 5.27.1)

v3.0.5 removes the remaining `transformers` docstring patch in this pack: the `ImageProcessorKwargs` `get_args_doc_from_source` patch (`patches/transformers_image_processor_kwargs_patch.py`, 262 lines) and its `prestartup_script.py` wiring (22 lines). With this removal, **this pack applies zero patches to `transformers`**.

This is a different patch from `patches/transformers_qwen_vl_docstring_patch.py` (Qwen VL `CausalLM` docstring patch, 248 lines), which was already removed in v3.0.3 (`f361c44`). The `ImageProcessorKwargs` patch was deliberately kept at v3.0.3 because upstream `transformers` 5.15.x still had missing or misnamed fields in its `*ImageProcessorKwargs` `TypedDict` docstrings. On `transformers` 5.27.1 - now guaranteed by the nunchaku 1.3.1.post1 / 1.3.1.post2 requirement `transformers>=5.27.1` - upstream documents all four fields, and the patch itself has been a no-op (`skipped: ... upstream fixed; patch not installed`) on every start.

The remaining patches (Qwen `apply_rotary_emb` compat, Z-Image `fuse_to_svdquant_linear` lazy-Linear, `ZImageModelPatcher` `fast_disk` compat, and the source-encoding rescue in `prestartup_script.py`) are unchanged. The requirements are unchanged: **nunchaku 1.3.1+ (install the `1.3.1.post2` wheel manually from Hugging Face), Python 3.13+, PyTorch 2.16.0+cu135 (CUDA 13.5), ComfyUI-nunchaku 1.2.0+**.

---

## 1. Changes in this release

| File | Change | Lines |
|---|---|---|
| `patches/transformers_image_processor_kwargs_patch.py` | Deleted entire file | -262 |
| `prestartup_script.py` | Removed `_IP_KWARGS_PATCH_PATH` (1 line) and the `ImageProcessorKwargs` `try` block plus its comment (21 lines); file goes from 198 to 176 lines | +0 / -22 |
| `md/NUNCHAKU_PATCH_REMOVAL_PLAN.md` | Recorded P1 removal and its measured results; updated remaining inventory to the four remaining patches (P2-P5) and the next candidate plans | +143 / -246 |
| `RELEASE_NOTES/changelog.md` / `zhmd/changelogzh.md` | Added `v3.0.5` entries; previous headings moved to `### v3.0.4` | +6 / -1 each |
| `__init__.py` | `__version__` `3.0.4` -> `3.0.5` | +1 / -1 |
| `pyproject.toml` | `version` `3.0.4` -> `3.0.5` | +1 / -1 |

Diff from `v3.0.4` (`6605cfc`) through the version bump commit (before the release-notes commit): 7 files changed, 157 insertions(+), 534 deletions(-).

Commits in this release (since tag `v3.0.4`, commit `6605cfc`):

- `fe10089` - `Remove the ImageProcessorKwargs docstring patch (supported minimum transformers is now 5.27.1)` (2 files, +0/-284)
- `3e17c89` - `Update the patch removal plan for the ImageProcessorKwargs removal` (`md/NUNCHAKU_PATCH_REMOVAL_PLAN.md`, 1 file, +143/-246)
- `1255779` - `Add v3.0.5 changelog entry` (`RELEASE_NOTES/changelog.md`, `zhmd/changelogzh.md`, 2 files, +12/-2)
- `9ffb500` - `chore(release): bump version to 3.0.5` (`__init__.py`, `pyproject.toml`, 2 files, +2/-2)

---

## 2. Why the patch could be removed

### 2.1 What the patch did and why it existed

Introduced at v2.5.9 (`8d82442`), `patches/transformers_image_processor_kwargs_patch.py` wrapped `transformers.utils.auto_docstring.get_args_doc_from_source` to add four fallback docstring entries (`high_res_size`, `merge_size`, `min_pixels`, `max_pixels`) for three upstream `TypedDict` docstring defects in `transformers` 5.15.1:

- `DeepseekVLHybridImageProcessorKwargs`: `high_res_size` had a stray leading space in its docstring entry so the parser never matched it.
- `Kimi_K25ImageProcessorKwargs`: docstring documented `merge_kernel_size` while the `TypedDict` annotation was `merge_size`.
- `PaddleOCRVLImageProcessorKwargs`: `min_pixels` / `max_pixels` annotations were not documented at all.

Those defects made `transformers` auto-docstring validation print `[ERROR] ... but not documented` lines at import time.

### 2.2 Why it stayed in v3.0.3 and v3.0.4

- In v3.0.3 (`f361c44`) the Qwen VL `CausalLM` docstring patch was removed under the v2.7.0 version-based condition (`transformers >= 5.23`, met by nunchaku `1.3.1.post1`/`post2` requiring `transformers>=5.27.1`). At that time the `ImageProcessorKwargs` patch was **kept** on purpose, as stated in the v3.0.3 release notes (`The remaining ImageProcessorKwargs docstring patch skipped ... line is still logged (that patch is kept; its own probe measured 5.93 s).`).
- Keeping it also matched the v3.0.3 non-goal of leaving non-Nunchaku docstring patches alone while only the no-op `transformers` patches that were clearly obsolete were trimmed.

### 2.3 Why it is removable now (measured facts)

1. **Dependency floor guarantees `transformers >= 5.27.1`.** The unofficial nunchaku `1.3.1.post2` wheel required since v3.0.0 declares `transformers>=5.27.1` in its package metadata (`importlib.metadata.requires("nunchaku")` on `1.3.1.post2+cu13.5torch2.16` returned `['transformers>=5.27.1', 'transformers==5.27.1; extra == "ci"']`). Environments on `transformers` 5.15.x are outside the supported baseline.
2. **Upstream `transformers` 5.27.1 already documents all four fields.** The module's own probe helpers confirmed upstream is fixed. Importing all five affected modules in a clean isolated process produced **0** `[ERROR] ... but not documented` lines (`CLEAN`).
3. **The wrapper is never installed on `transformers` 5.27.1.** Both the isolated probe and live ComfyUI startup logs printed `ImageProcessorKwargs docstring patch skipped: affected transformers modules import without docstring errors (upstream fixed; patch not installed)`. So the patch changed no runtime behavior at all.
4. **Only the check itself had a real startup cost.** To reach that "skip" result on every single launch, `apply_transformers_image_processor_kwargs_patch()` (`:190-249`) did `importlib.import_module("transformers.utils.auto_docstring")` in the ComfyUI process (`:209`) and then ran `subprocess.run([python_exe, "-c", code], ...)` (`:161`) spawning a separate Python process that imported `transformers` and the five image-processing modules again. In the 2026-12-30 `14:47:45` startup, this pack's prestartup took **`17.5 seconds`** (`Prestartup times for custom nodes`). In an isolated re-measurement with `PIP_USER`/`PYTHONUSERBASE`/`PYTHONPATH` cleared, the parent import took `1.08` s and the subprocess probe took `19.75` s.

Removing the file and its wiring deletes the dead check and keeps behavior identical (the wrapper was never installed anyway).

---

## 3. Exact removal

- Deleted `patches/transformers_image_processor_kwargs_patch.py` (262 lines, LF): `_EXTRA_KWARGS`, `_AFFECTED_MODULES`, `_make_patched_get_args_doc_from_source`, `_import_probe_reports_clean`, `apply_transformers_image_processor_kwargs_patch`, and its status helpers.
- Removed from `prestartup_script.py` (CRLF preserved in the repository):
  - `_IP_KWARGS_PATCH_PATH` constant (`:146` before removal).
  - The comment block, `try:` / `except` and `_load_patch_module(...)` call for `comfyui_qwenimageloraloader_image_processor_kwargs_patch_prestartup` (21 lines).
  - `prestartup_script.py` went from 198 lines to 176 lines (CRLF = 176, bare LF = 0).
- Deliberately **kept unchanged**:
  - `prestartup_script.py` source-encoding rescue (`:17-142` in the updated file) and its `importlib` / `importlib.util` imports, because `_load_patch_module` and `_patch_module` still load `patches/nunchaku_patch.py` for `apply_qwen_image_apply_rotary_emb_compat`.
  - All patches in `patches/nunchaku_patch.py` (`apply_rotary_emb` compat, `fuse_to_svdquant_linear` lazy-Linear patch, `ZImageModelPatcher` `fast_disk` patch) and `__init__.py` log text.

---

## 4. Verification performed for v3.0.5

### 4.1 Static checks

- `python -B -m py_compile` with `PYTHONDONTWRITEBYTECODE=1` passed on `prestartup_script.py` (no `.pyc` written to the repo).
- Residual-reference grep on `prestartup_script.py` for `ImageProcessorKwargs`, `IP_KWARGS`, `transformers_image_processor_kwargs`, `_ip_kwargs`: **0 matches**.
- Repo diff of commit `fe10089` for `prestartup_script.py`: `22 deletions(-)` only (no unrelated line edits, CRLF count 176 / 176 lines).
- `git diff --check` clean; `git config --list` contains no `user.signingkey` / `gpg.*` entries (signing settings are never written to git config).

### 4.2 Live startup and node registration

Live `custom_nodes/ComfyUI-QwenImageLoraLoader` is a file-copy deployment, so it was updated directly:
- `prestartup_script.py` written with the live copy's existing LF line endings (text identical to the repo file: 176 lines, CRLF = 0 in live).
- Live `patches/transformers_image_processor_kwargs_patch.py` deleted, and both stale `.pyc` files for that module (`cpython-313.pyc` and `cpython-314.pyc`) removed from `live/patches/__pycache__`.
- Pre-edit live files backed up outside the repository before writing.

Restart:
- `source_comfyui_restart_comfyui` (`action: "restart"`) refused to relaunch on Windows by design and left ComfyUI running.
- Restarted via ComfyUI-Manager `POST /manager/reboot` (`os.execv(sys.executable, ...)` re-exec preserving cwd and environment). Server returned on `/system_stats` after 36.1 s with ComfyUI `0.50.0`, Python `3.14.11`, PyTorch `2.16.0+cu135`.

Measured startup results from `user/comfyui.log` (`2026-12-30 18:02:43` startup):

| Check | Before removal (`14:47` startup) | After removal (`18:02` startup) |
|---|---|---|
| `Prestartup times` for `ComfyUI-QwenImageLoraLoader` | `17.5 seconds` | **`0.0 seconds`** |
| Log lines containing `ImageProcessorKwargs` | 1 skip line every start | **0** |
| `Traceback (most recent call last)` lines (startup + run) | - | **0** |
| `apply_rotary_emb compat` log lines | Present (P2 kept) | Present as expected (P2 untouched) |

Pack node registration via `/object_info` after restart (all present):
`NunchakuQwenImageLoraLoader`, `NunchakuQwenImageLoraStackV1`, `NunchakuQwenImageLoraStackV2`, `NunchakuQwenImageLoraStackV3`, `NunchakuZImageTurboLoraStackV1`, `NunchakuZImageTurboLoraStackV4`, `Krea2ControlNetLoraLoader` (`NunchakuZImageDiTLoader` from `ComfyUI-nunchaku` also present).

### 4.3 Live generation via ComfyUI MCP

- Graph submitted with `source_comfyui_enqueue_workflow` (`action: "enqueue"`, `wait: false`): `prompt_id` `802a41f1-170e-4f6c-9b41-5bd7b72eaf26`.
- Graph source: the Z-Image-Turbo LoRA stack workflow file used for testing, read from disk as saved (27 active `mode: 0` nodes, positive `CLIPTextEncode` text connected through `ShowText` to `Text Concatenate`).
- Key nodes: `NunchakuZImageDiTLoader` (`svdq-fp4_r128-z-image-turbo.safetensors`) -> `NunchakuZImageTurboLoraStackV4` (`lora_name_1 = zit\retro_scifi-90s_anime_style_Z_image_turbo.safetensors`, `lora_strength_1 = 1`, `lora_count = 1`, `toggle_all = true`) -> `ModelSamplingAuraFlow` (`shift` 3.1) -> `EasyCache` -> `KSampler` (`euler` / `simple`, 12 steps, cfg 1) -> `VAEDecodeTiled` -> `PreviewImage` and `HSWQSaveImage`.
- Result: `status_str: success`, `completed: true`, `Prompt executed in 48.96 seconds` (execution wall time measured from server timestamps: `48.96` s).
- LoRA application in the server log:
  - `Slot 1: | 'zit\retro_scifi-90s_anime_style_Z_image_turbo.safetensors' | strength=1.0 | toggle_all=True | enabled_1=True | final_enabled=True | -> APPLIED OK`
  - `Layers Applied:       150 (Attention/MLP)` and `Modulation Patched:   0 (AWQ add_lora_delta)`.
- Output images fetched with `source_comfyui_get_image` (`ComfyUI_temp_kbrru_00001_.png`, 1216x1216) and inspected: 1990s anime cel-shaded style of the LoRA is clearly present (blonde wavy hair, blue circular chest light, red roses, mechanical background, clean flat-color shading).
- Housekeeping note: because ComfyUI restarts its filename counter, the workflow's `HSWQSaveImage` (`filename_prefix = "ComfyUI"`) saved `ComfyUI_16590.png` over an older same-named file from earlier that day. That is the workflow's normal numbering behavior after a restart.

---

## 5. Not verified / limits

- `transformers` versions older than `5.27.1` (for example `5.15.x`) are **not verified** in this release. They are outside the supported dependency range of nunchaku `1.3.1.post1` / `1.3.1.post2` (`transformers>=5.27.1`), and users on such versions must update `transformers` as required by nunchaku.
- None of the other remaining patches (`apply_rotary_emb` compat, `fuse_to_svdquant_linear` lazy-Linear, `ZImageModelPatcher` `fast_disk`, or source-encoding rescue) were changed or re-audited for removal in this release.
- Commit and tag signing: this release uses standard commits and an annotated tag. No git signing configuration is stored in git config. Verified/signature rewriting (`git-verified-on-demand`) is only applied on a separate explicit instruction.
- Live `custom_nodes` files were updated by file copy. `__init__.py` `__version__` and release docs are synced as file copies and `__version__` in the running process changes on the next restart.

---

## 6. Requirements and installation

Unchanged from v3.0.4:

- **Manual installation of the unofficial nunchaku wheel is required.** Requirements: Python 3.13+, PyTorch 2.16.0+cu135 (CUDA 13.5), ComfyUI-nunchaku 1.2.0+, and `transformers >= 5.27.1` (required by the wheel metadata).
- Wheels: [Hugging Face - ussoewwin/Nunchaku-Unofficial](https://huggingface.co/ussoewwin/Nunchaku-Unofficial) (v1.3.1.post2; four variants: Windows/Linux x Python 3.13/3.14).
- The full installation instructions are in the **How to install** section of [README.md](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/README.md) and [zhmd/README.md](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/zhmd/README.md).
- To update this node pack:

```bash
cd ComfyUI/custom_nodes/ComfyUI-QwenImageLoraLoader
git pull origin main
```

Then restart ComfyUI.

---

## 7. Links and references

- Full changelog: [`RELEASE_NOTES/changelog.md`](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/RELEASE_NOTES/changelog.md) / [`zhmd/changelogzh.md`](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/zhmd/changelogzh.md)
- Previous release notes (v3.0.4): [Release v3.0.4](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v3.0.4)
- Patch removal plan: [`md/NUNCHAKU_PATCH_REMOVAL_PLAN.md`](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/md/NUNCHAKU_PATCH_REMOVAL_PLAN.md)
- 中文版本说明: [zhmd/v3.0.5.md](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/zhmd/v3.0.5.md)
