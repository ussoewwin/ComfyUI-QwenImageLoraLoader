<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/zhmd/v3.0.3.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

# v3.0.3 — Removing the Qwen VL CausalLM Docstring Patch (supported minimum transformers 5.27.1)

v3.0.3 is a patch release in the v3.0.x line. It removes the Qwen VL CausalLM docstring patch (`patches/transformers_qwen_vl_docstring_patch.py`, 248 lines) and its `prestartup_script.py` wiring (15 lines). The removal condition recorded in the v2.7.0 release notes is now met: the patch is removed once the supported minimum `transformers` is 5.23 or later, and the unofficial nunchaku 1.3.1.post1 / 1.3.1.post2 required since v3.0.0 declares `transformers>=5.27.1`.

On transformers 5.27.1 the patch was already a no-op: its subprocess import probe ran on every ComfyUI start, reported clean, and installed no wrapper. Removing it drops that probe: the `CausalLM ModelOutput docstring patch skipped ...` startup log line is gone and the prestartup time of this node pack falls from 14.5 s to 6.7 s (measured after a restart).

No node logic changed in this release; the only code change is the removal of the patch module and its wiring.

---

## 1. Changes in this release

| File | Change | Lines |
|---|---|---|
| `patches/transformers_qwen_vl_docstring_patch.py` | Deleted | -248 |
| `prestartup_script.py` | Removed `_DOCSTRING_PATCH_PATH` (1 line) and the `try` block that loaded and applied the patch (14 lines); the file goes from 213 to 198 lines | -15 |
| `RELEASE_NOTES/changelog.md` | Added the `### v3.0.3 (latest)` entry; the previous heading became `### v3.0.2` | +6 / -1 |
| `zhmd/changelogzh.md` | Added the `### v3.0.3 (最新)` entry; the previous heading became `### v3.0.2` | +6 / -1 |
| `__init__.py` | `__version__ = "3.0.2"` -> `"3.0.3"` | +1 / -1 |
| `pyproject.toml` | `version = "3.0.2"` -> `"3.0.3"` | +1 / -1 |

Full diff from `v3.0.2` to `v3.0.3`: 6 files changed, 14 insertions(+), 267 deletions(-). The removal itself is 2 files, 263 deletions.

Commits in this release (since tag `v3.0.2`):

- `f361c44` — `Remove the Qwen VL CausalLM docstring patch (supported minimum transformers is now 5.27.1)` (`patches/transformers_qwen_vl_docstring_patch.py` deleted, `prestartup_script.py`, 2 files, +0/-263)
- `99307ed` — `Add v3.0.3 changelog entry` (`RELEASE_NOTES/changelog.md`, `zhmd/changelogzh.md`, 2 files, +12/-2)
- `e565b47` — `chore(release): bump version to 3.0.3` (`__init__.py`, `pyproject.toml`, 2 files, +2/-2)

---

## 2. Why the patch can be removed now

The v2.7.0 release notes recorded the removal condition in section 6 ("Removing it again"):

> The condition is version-based, not opinion-based: remove the patch once the supported minimum `transformers` is 5.23 or later. At that point the same measurement that justified v2.6.9 applies to every supported stack, and `git revert 811b226` removes both the file and the wiring.

The condition is met:

- Since v3.0.0 this node pack requires nunchaku 1.3.1+ and its install instructions point at the unofficial wheels from `ussoewwin/Nunchaku-Unofficial`.
- The unofficial nunchaku `1.3.1.post1` and `1.3.1.post2` both declare `transformers>=5.27.1` in their `pyproject.toml` (line 34).
- The 1.3.1-line wheels on Hugging Face are exactly the post1 and post2 wheels (four variants each); no wheel exists for a `transformers` floor below 5.27.1.
- The live environment (`python_embeded`) has transformers 5.27.1 and nunchaku 1.3.1.post2 installed.

### 2.1 What the patch did

The patch wrapped `transformers.utils.auto_docstring.get_args_doc_from_source` so that, for `ModelOutputArgs`, `loss` and `logits` were merged from `CausalLMOutputWithPast.__doc__`. It existed for transformers releases before 5.23, where importing the `qwen3_vl` / `qwen2_5_vl` modelings printed `[ERROR] ... loss/logits ... but not documented`.

Two gates decided whether the wrapper was installed:

1. native gate — does `ModelOutputArgs` already document `loss` and `logits`;
2. import gate — a subprocess import of both modelings, counting `[ERROR]` lines.

On 5.27.1 the native gate is still false (`ModelOutputArgs` has 31 fields and no `loss`/`logits`), so the subprocess import gate ran at every startup and decided to install nothing.

### 2.2 What 5.27.1 does (measured)

- `transformers.models.qwen3_vl.modeling_qwen3_vl` and `transformers.models.qwen2_5_vl.modeling_qwen2_5_vl` contain 0 references to `ModelOutputArgs`; their output class is `MultimodalCausalLMOutputWithPast` (`transformers/modeling_outputs.py:573`), whose docstring documents `loss` and `logits`.
- A direct subprocess import of both modelings in the live `python_embeded`: 6.07 s, 0 `[ERROR]` loss/logits lines.
- The startup log before the removal showed the patch's skip line: `CausalLM ModelOutput docstring patch skipped: Qwen VL ModelOutput docstrings resolve loss/logits without docstring errors (upstream fixed - patch not installed)`.

---

## 3. How the removal was done

- `patches/transformers_qwen_vl_docstring_patch.py` deleted; in `prestartup_script.py`, the `_DOCSTRING_PATCH_PATH` constant and the `try:` block that loaded the module and called `apply_transformers_causal_lm_docstring_patch()` were removed.
- The literal `git revert 811b226` does not apply cleanly to the current tree: the patch file was ASCII-normalized in v2.7.2 (5 lines changed) and `prestartup_script.py` was rewritten in the same release (source-encoding rescue, 149 lines changed). The removal is the same two files and the same 263 deletions as the v2.6.9 removal commit `8ec3c00`.
- `grep` across `.py` files for the module name, the constant and the apply function: 0 matches remain. `ast.parse` of `prestartup_script.py` passes (198 lines).
- Unchanged on purpose: `patches/transformers_image_processor_kwargs_patch.py` (a different docstring patch with its own probe) and the other patches.

---

## 4. Verification performed for v3.0.3

Static checks:

- `git diff --stat v3.0.2..v3.0.3`: 6 files changed, 14 insertions(+), 267 deletions(-); `git diff --check` clean; working tree clean.
- Blob of `prestartup_script.py` after the change matches the pushed GitHub content (`e52c8ef9...`); `patches/transformers_qwen_vl_docstring_patch.py` returns HTTP 404 on GitHub.
- The live `custom_nodes` copy was updated (`prestartup_script.py` LF-normalized, SHA-256 `9416bbf9...`; the live patch file and its two `.pyc` caches removed).

Runtime checks (via ComfyUI MCP, after a ComfyUI-Manager reboot):

- Queue empty (`running 0`, `pending 0`) before the reboot; `/api/manager/reboot` issued; `/api/system_stats` returned 200 after 39 s.
- Startup log (2026-12-30 11:07:19 start):
  - `CausalLM ModelOutput docstring patch ...` lines: 0 (before the removal: 1 line, at the 10:49:08 start).
  - `[ERROR]` lines: 0; no traceback.
  - `Prestartup times for custom nodes`: 6.7 s for `ComfyUI-QwenImageLoraLoader` (14.5 s at the last start before the removal, 10:49:08; earlier starts that morning 14.9 s and 20.2 s).
  - Prestartup phase total: 7.9 s (11:07:19.830 -> 11:07:27.758) vs 17.2 s before (10:49:08.949 -> 10:49:26.160).
  - The remaining `ImageProcessorKwargs docstring patch skipped ...` line is still logged (that patch is kept; its own probe measured 5.93 s).
- MCP `get_system_stats`: ComfyUI 0.50.0, Python 3.14.11, PyTorch 2.16.0+cu135, RTX 5060 Ti.
- MCP node info for `NunchakuQwenImageLora`: 4 nodes registered (`NunchakuQwenImageLoraLoader`, `NunchakuQwenImageLoraStackV1`, `V2`, `V3`).
- Note: a ComfyUI-Manager reboot starts ComfyUI without `--windows-standalone-build` in `argv` (`main.py --use-sage-attention --output-directory ...`).

---

## 5. Requirements and installation

Unchanged from v3.0.2:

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
- Previous release notes (v3.0.2): [Release v3.0.2](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v3.0.2)
- v2.7.0 release notes (records the removal condition): [Release v2.7.0](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.7.0)
- 中文版本说明: [zhmd/v3.0.3.md](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/zhmd/v3.0.3.md)
