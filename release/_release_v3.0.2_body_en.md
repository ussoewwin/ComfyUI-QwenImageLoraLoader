<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/zhmd/v3.0.2.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

# v3.0.2 — Install Wheel Table Updated to nunchaku 1.3.1.post2

v3.0.2 is a patch release in the v3.0.x line. Its change is documentation: the "How to install" wheel table in the English and Chinese READMEs now names the unofficial nunchaku **1.3.1.post2** wheels (Windows/Linux x Python 3.13/3.14) instead of the 1.3.1.post1 wheels. There are no node code changes in this release; `__init__.py` and `pyproject.toml` change only the version string (3.0.1 -> 3.0.2).

The requirements are unchanged from v3.0.1: **nunchaku 1.3.1+ (install the `1.3.1.post2` wheel manually from Hugging Face), Python 3.13+, PyTorch 2.16.0+cu135 (CUDA 13.5), ComfyUI-nunchaku 1.2.0+**.

---

## 1. Changes in this release

| File | Change | Lines |
|---|---|---|
| `README.md` | "How to install": the Hugging Face line `(v1.3.1.post1)` -> `(v1.3.1.post2)`, and the 4 wheel filenames in the table `nunchaku-1.3.1.post1+cu13.5torch2.16-...` -> `nunchaku-1.3.1.post2+cu13.5torch2.16-...` | +5 / -5 |
| `zhmd/README.md` | The same 5 changes in the Chinese README ("如何安装") | +5 / -5 |
| `RELEASE_NOTES/changelog.md` | Added the `### v3.0.2 (latest)` entry (summary + release note link); the previous entry heading became `### v3.0.1` | +5 / -1 |
| `zhmd/changelogzh.md` | Added the `### v3.0.2 (最新)` entry; the previous heading became `### v3.0.1` | +5 / -1 |
| `__init__.py` | `__version__ = "3.0.1"` -> `__version__ = "3.0.2"` | +1 / -1 |
| `pyproject.toml` | `version = "3.0.1"` -> `version = "3.0.2"` | +1 / -1 |

Full diff from `v3.0.1` to `v3.0.2`: 6 files changed, 22 insertions(+), 14 deletions(-).

Commits in this release (since tag `v3.0.1`, whose commit is `d32a127`):

- `e06da40` — `Point the How to install wheel table at nunchaku 1.3.1.post2` (`README.md`, `zhmd/README.md`, 2 files, +10/-10)
- `b57d829` — `Add v3.0.2 changelog entry` (`RELEASE_NOTES/changelog.md`, `zhmd/changelogzh.md`, 2 files, +10/-2)
- `3c9582d` — `chore(release): bump version to 3.0.2` (`__init__.py`, `pyproject.toml`, 2 files, +2/-2)

---

## 2. The nunchaku 1.3.1.post2 wheels now listed

All four wheels are published on [Hugging Face — ussoewwin/Nunchaku-Unofficial](https://huggingface.co/ussoewwin/Nunchaku-Unofficial). Sizes and SHA-256 below were read from the Hugging Face repository API (`/api/models/ussoewwin/Nunchaku-Unofficial/tree/main?recursive=true`) on 2026-12-30.

| OS | Python | Wheel | Size (bytes) | SHA-256 |
|---|---|---|---|---|
| Windows | 3.14 | `nunchaku-1.3.1.post2+cu13.5torch2.16-cp314-cp314-win_amd64.whl` | 160,383,532 | `4599cfd93636cbb8cd8dd69748a61b538cbcfde16fac1922f6a703434cab7ace` |
| Windows | 3.13 | `nunchaku-1.3.1.post2+cu13.5torch2.16-cp313-cp313-win_amd64.whl` | 159,985,021 | `e9dd2eeb3cc0b09286202472174b603598849bbc04d3b25a010cf29425d9895c` |
| Linux | 3.14 | `nunchaku-1.3.1.post2+cu13.5torch2.16-cp314-cp314-linux_x86_64.whl` | 186,406,775 | `8fcf6b4055ec3d300b40f240c77f74161c41c2518e0d2c9dc2d170bfde235d20` |
| Linux | 3.13 | `nunchaku-1.3.1.post2+cu13.5torch2.16-cp313-cp313-linux_x86_64.whl` | 186,475,000 | `9a64b47b5a641396a43c6e237fd3a67869c2b0914492158a4328a6ba0eebb004` |

The 1.3.1.post1 wheels are still present on Hugging Face alongside the post2 ones, so existing installations that still use post1 are not broken by this release; the README table now points at post2.

---

## 3. What nunchaku 1.3.1.post2 is (summary)

nunchaku 1.3.1.post2 is a bug-fix release of the unofficial fork [ussoewwin/nunchaku-unofficial](https://github.com/ussoewwin/nunchaku-unofficial), based on a review of issues filed on the upstream repository [nunchux-ai/nunchaku](https://github.com/nunchux-ai/nunchaku):

| Upstream issue | Issue | Fix in 1.3.1.post2 |
|---|---|---|
| [#963](https://github.com/nunchux-ai/nunchaku/issues/963) | `kernels::cast` reads and writes past the end of the tensor when `numel` is not a multiple of 8192 | bounds guard and scalar tail path in `cast_kernel` (`src/kernels/misc_kernels_impl.cuh`) |
| [#938](https://github.com/nunchux-ai/nunchaku/issues/938) | PuLID `is_contiguous` assertion failure in C++ `to_torch()` (and non-contiguous `from_torch` inputs) | strided `from_blob` handling in `to_torch`; `.contiguous()` for non-contiguous `from_torch` inputs (`src/interop/torch.cpp`) |
| [#932](https://github.com/nunchux-ai/nunchaku/issues/932) | C++ `rotary_emb` shape assertion aborting the process | replaced the `assert` with `std::runtime_error` carrying the shape details (`src/kernels/zgemm/gemm_w4a4_launch_impl.cuh`) |
| [#862](https://github.com/nunchux-ai/nunchaku/issues/862) | `wtscale` lost on model save because of destructive `.pop()` in `patch_scale_key` | non-destructive read; `wtscale` persisted in `state_dict` as BF16 `[1]` (`_save_to_state_dict` / `_load_from_state_dict`) and omitted when the BF16 value is `1.0` for ComfyUI-nunchaku plugin compatibility (`nunchaku/models/linear.py`) |
| [#950](https://github.com/nunchux-ai/nunchaku/issues/950) | Hopper (`sm_90`) support gate for INT4 | `sm_90` accepted in `check_hardware_compatibility` for `int4` (`sm_100` unchanged) |

The full technical release note for nunchaku 1.3.1.post2 (including its own verification section) is [ussoewwin/nunchaku-unofficial — Release v1.3.1.post2](https://github.com/ussoewwin/nunchaku-unofficial/releases/tag/v1.3.1.post2).

---

## 4. Verification performed for v3.0.2

This release changes documentation and the version string only. No runtime code changed, so no new runtime test was run for this release; the v3.0.1 runtime verification remains applicable to the node code, which is unchanged.

Static checks actually performed:

- `git diff --stat v3.0.1..v3.0.2`: 6 files changed, 22 insertions(+), 14 deletions(-) (per-file table in section 1).
- `git diff --check`: clean; working tree clean.
- The four wheel filenames in `README.md` and `zhmd/README.md` were matched against the Hugging Face repository tree API: 4/4 names exist.
- `git grep post1 README.md zhmd/README.md`: 0 matches after the change.
- `__init__.py` parses (`ast.parse`) and `__version__` is `3.0.2`; `pyproject.toml` has `version = "3.0.2"`.
- Line endings preserved (working files CRLF; the diff contains only the 22/14 lines above).

---

## 5. Requirements and installation

- **Manual installation of the unofficial nunchaku wheel is required.** Requirements: Python 3.13+, PyTorch 2.16.0+cu135 (CUDA 13.5), ComfyUI-nunchaku 1.2.0+.
- Wheels: [Hugging Face — ussoewwin/Nunchaku-Unofficial](https://huggingface.co/ussoewwin/Nunchaku-Unofficial) (v1.3.1.post2; four variants: Windows/Linux x Python 3.13/3.14).
- Install commands (replace `<wheel>` with the matching filename from the table in section 2; Windows portable = `bat`, Linux or venv = `bash`):

```bat
.\python_embeded\python.exe -m pip install https://huggingface.co/ussoewwin/Nunchaku-Unofficial/resolve/main/<wheel>
```

```bash
pip install https://huggingface.co/ussoewwin/Nunchaku-Unofficial/resolve/main/<wheel>
```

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
- Previous release notes (v3.0.1): [Release v3.0.1](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v3.0.1)
- Unofficial nunchaku v1.3.1.post2: [Release v1.3.1.post2](https://github.com/ussoewwin/nunchaku-unofficial/releases/tag/v1.3.1.post2)
- Wheels: [Hugging Face — ussoewwin/Nunchaku-Unofficial](https://huggingface.co/ussoewwin/Nunchaku-Unofficial)
- Upstream issues referenced: [#963](https://github.com/nunchux-ai/nunchaku/issues/963), [#938](https://github.com/nunchux-ai/nunchaku/issues/938), [#932](https://github.com/nunchux-ai/nunchaku/issues/932), [#862](https://github.com/nunchux-ai/nunchaku/issues/862), [#950](https://github.com/nunchux-ai/nunchaku/issues/950)
- 中文版本说明: [zhmd/v3.0.2.md](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/zhmd/v3.0.2.md)
