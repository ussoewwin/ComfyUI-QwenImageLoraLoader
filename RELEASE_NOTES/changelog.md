<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/zhmd/changelogzh.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

### v3.0.5 (latest)
- **Removed**: the `ImageProcessorKwargs` docstring patch (`patches/transformers_image_processor_kwargs_patch.py`, 262 lines) and its `prestartup_script.py` wiring (22 lines: the `_IP_KWARGS_PATCH_PATH` constant and the `try` block that loaded and applied it). The patch worked around transformers 5.15.x docstring typos (`high_res_size` in `DeepseekVLHybridImageProcessorKwargs`, `merge_size` in `Kimi_K25ImageProcessorKwargs`, and `min_pixels`/`max_pixels` in `PaddleOCRVLImageProcessorKwargs`) and was kept at v3.0.3 while upstream was still broken. With nunchaku `1.3.1.post1`/`1.3.1.post2` declaring `transformers>=5.27.1` (`Requires-Dist` verified on `1.3.1.post2+cu13.5torch2.16`), all four fields are documented upstream in `transformers` 5.27.1: the five affected modules import with 0 `not documented` errors and the patch itself already skipped installation on every start. Removing it drops the prestartup `transformers` import and the per-start `subprocess.run` probe that only confirmed nothing needed patching. Remaining patches are unchanged (`apply_rotary_emb` compat, Z-Image `fuse_to_svdquant_linear` lazy-Linear, `ZImageModelPatcher` `fast_disk` compat, and the source-encoding rescue in `prestartup_script.py`).
  - Verified on ComfyUI 0.50.0 (Python 3.14.11, PyTorch 2.16.0+cu135, RTX 5060 Ti, nunchaku 1.3.1.post2, transformers 5.27.1) after a ComfyUI-Manager `/manager/reboot` restart: `Prestartup times` for this pack `0.0 seconds` (17.5 s at the 14:47 startup before removal), 0 `ImageProcessorKwargs` log lines, 0 `Traceback` lines, all pack LoRA loader nodes registered in `/object_info`, and a Z-Image-Turbo workflow using `NunchakuZImageTurboLoraStackV4` and `retro_scifi-90s_anime_style_Z_image_turbo.safetensors` at strength 1.0 run via ComfyUI MCP `enqueue_workflow` finished `success` in 48.96 s with `Layers Applied: 150`.
- **Technical Details**: See [v3.0.5 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v3.0.5)

### v3.0.4
- **Removed**: the QwenImage manual planar LoRA injection (`forward_with_manual_planar_injection` and its `planar_ok` block in `apply_nunchaku_patch()` in `patches/nunchaku_patch.py`). AWQ modulation layer LoRA (`img_mod`/`txt_mod`) now applies its delta through the nunchaku core `AWQW4A16Linear.add_lora_delta` hook (`scale=1.0`, LoRA strength is already baked into `final_B`) and registers an `awq_mod_delta` slot in `model._lora_slots`; `reset_lora_v2` calls `clear_lora_deltas()` on all `img_mod`/`txt_mod` modules unconditionally, independent of `_lora_slots`. The `_lora_original_forward` restore and `_is_modulation_layer` tagging in the modulation branch were removed. Startup log text, the composition report label, the V1 `apply_awq_mod` tooltip, and the English and Chinese READMEs were updated to match. The remaining patches are unchanged (Z-Image `fuse_to_svdquant_linear` lazy-Linear, `ZImageModelPatcher` `fast_disk` compat, `apply_rotary_emb` compat).
- **Fixed**: two bugs that surfaced during implementation and verification of this migration (modulation `lora_deltas` only; non-modulation paths are unchanged):
  - Modulation `final_A`/`final_B` were built on `module.qweight.device`, which is on CPU under offload, so core `AWQW4A16Linear.forward` (`x_flat @ a.t() @ b.t()`) failed with `RuntimeError: Expected all tensors to be on the same device, but got mat2 is on cpu, different from other tensors on cuda:0`. They are now built on `_get_compute_device()` (ComfyUI's compute device).
  - `lora_deltas` is a plain Python attribute, which core `CPUOffloadManager.load_block` (`copy_params_into` - parameters/buffers/`wtscale` only) never copies into its ping-pong `buffer_blocks`, so offloaded blocks did not receive `lora_deltas` or kept stale values after recomposition. Instance-level `load_block` wrappers are now installed on the affected model's `offload_manager` (including managers re-created by `set_offload`) to copy `lora_deltas` from `transformer_blocks[block_idx]` onto `buffer_blocks[block_idx % 2]` after the stock load. Global classes are not modified.
  - Verified on ComfyUI 0.50.0 (Python 3.14.11, PyTorch 2.16.0+cu135, RTX 5060 Ti, nunchaku 1.3.1.post2): `add_lora_delta` output matched `(x_flat @ a.t()) @ b.t() * scale` cast to output dtype bitwise and `clear_lora_deltas()` restored the exact base output; Z-Image Turbo regression succeeded (17.52 s). After the device fix and via ComfyUI MCP, DiT `cpu_offload="enable"` with `NunchakuQwenImageLoraStackV3` succeeded (41.57 s, `Modulation Patched: 120`), and switching to the single `NunchakuQwenImageLoraLoader` (modulation OFF) reset cleanly (`Modulation Patched: 0`).
- **Technical Details**: See [v3.0.4 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v3.0.4)

### v3.0.3
- **Removed**: the Qwen VL CausalLM docstring patch (`patches/transformers_qwen_vl_docstring_patch.py`, 248 lines) and its `prestartup_script.py` wiring (15 lines: the `_DOCSTRING_PATCH_PATH` constant and the `try` block that loaded and applied it), following the version-based removal condition recorded in the v2.7.0 release notes: the patch goes once the supported minimum `transformers` is 5.23 or later, and the unofficial nunchaku 1.3.1.post1/post2 that this pack requires declares `transformers>=5.27.1`. On transformers 5.27.1 the patch was already a no-op - its subprocess import probe reported clean and installed no wrapper - so removing it drops that probe: the `CausalLM ModelOutput docstring patch skipped ...` startup log line is gone and the prestartup time of this pack falls from 14.5 s to 6.7 s.
  - Verified on ComfyUI 0.50.0 (Python 3.14.11, PyTorch 2.16.0+cu135, RTX 5060 Ti, nunchaku 1.3.1.post2, transformers 5.27.1) after a ComfyUI-Manager reboot issued through ComfyUI MCP: 0 `CausalLM` log lines, 0 `[ERROR]` lines, the four `NunchakuQwenImageLora*` nodes registered, and the `Prestartup times` line for this pack 6.7 s (14.5 s on the last start before the removal).
- **Technical Details**: See [v3.0.3 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v3.0.3)

### v3.0.2
- **Changed**: the install instructions now point at the unofficial nunchaku **1.3.1.post2** wheels. The "How to install" wheel table in the English and Chinese READMEs lists the `nunchaku-1.3.1.post2+cu13.5torch2.16-...` wheels for Windows/Linux and Python 3.13/3.14 from [Hugging Face](https://huggingface.co/ussoewwin/Nunchaku-Unofficial); the 1.3.1.post1 wheel filenames were replaced. nunchaku 1.3.1.post2 is a bug-fix release of the 1.3.1 line from upstream issue review: `kernels::cast` bounds (#963), non-contiguous tensor interop (#938), `rotary_emb` error handling (#932), `wtscale` persistence (#862) and the `sm_90` INT4 gate (#950). No node code changed in this release.
- **Technical Details**: See [v3.0.2 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v3.0.2)

### v3.0.1
- **Removed**: the `copy_params_into` monkey patch (`_safe_copy_params_into`, `apply_nunchaku_copy_params_patch`, `_copy_params_patched`). nunchaku 1.3.1.post1 implements the hardened `copy_params_into` in core (`nunchaku/utils.py:336-387`): name-matched parameter/buffer/module copying with positional fallback and `wtscale` reset (`1.0` for `nvfp4`, `None` otherwise) under `hasattr` guards. The remaining patches are unchanged (Z-Image `fuse_to_svdquant_linear` lazy-Linear patch, `ZImageModelPatcher` `fast_disk` compat, QwenImage manual planar injection, `apply_rotary_emb` compat shim); the startup log no longer prints `Patched nunchaku.copy_params_into ...`.
  - Verified on ComfyUI 0.50.0 (Python 3.14.11, PyTorch 2.16.0+cu135, RTX 5060 Ti, DynamicVRAM/AIMDO enabled, nunchaku 1.3.1.post1): the startup log shows the remaining patches applied, no `copy_params_into` patch log, and no errors; a Qwen Image CPU-offload run (`NunchakuQwenImageDiTLoader`, `nunchaku_qwen_image_2512_best_quality_fp4.safetensors`, `cpu_offload="enable"` - the CPUOffloadManager path that calls core `copy_params_into` at every sampling step) completed in 53.83 s (1024x1024, 10 steps, cfg 2.5, euler/simple, seed 42) with a normal output image; a Z-Image Turbo regression run (1024x1024, 8 steps, cfg 1.0, euler/simple, seed 42) completed in 15.29 s with a normal output image.
- **Technical Details**: See [v3.0.1 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v3.0.1)

### v3.0.0
- **Changed**: **Major release - the node pack moves to the unofficial nunchaku 1.3.1+ baseline and begins the staged removal of its nunchaku compatibility patches.** Upstream nunchaku is no longer being updated, so this project now builds on the maintained fork (`ussoewwin/nunchaku-unofficial`). **nunchaku 1.3.1+ must be installed manually**: prebuilt wheels (v1.3.1.post1, Python 3.13/3.14, PyTorch 2.16.0+cu135, CUDA 13.5) are distributed on [Hugging Face](https://huggingface.co/ussoewwin/Nunchaku-Unofficial). Support policy: Python 3.13+ only, latest PyTorch only, ComfyUI-nunchaku 1.2.0+.
  - The English and Chinese READMEs now have a "How to install" section: the nunchaku 1.3.1 manual wheel table with install commands, ComfyUI-nunchaku, and this node pack.
  - The removal policy is the one announced in the README: fixes belong in the Nunchaku library; patches are removed in stages.
- **Removed**: the `SVDQW4A4Linear.from_linear` monkey patch (`_patched_svdqw4a4_from_linear`, `apply_svdqw4a4_lazy_linear_patch`, `_svdq_from_linear_patched`). nunchaku 1.3.1.post1 implements the same fix in core `nunchaku/models/linear.py`: `from_linear` checks `"torch_dtype" in kwargs` first (the old `kwargs.pop("torch_dtype", linear.weight.dtype)` evaluated `linear.weight.dtype` even when `torch_dtype` was passed), falls back to `torch.bfloat16` when `linear.weight is None`, and resolves the device from kwargs, weight, or CUDA. Before this release the node's patch overrode that core implementation and raised `TypeError` when `weight is None` and `torch_dtype` was omitted; now the core implementation runs directly. The startup log line was updated accordingly (`Z-Image lazy Linear compat ...`).
  - Remaining patches are unchanged for now: Z-Image `fuse_to_svdquant_linear` lazy-Linear patch, `ZImageModelPatcher` `fast_disk` compat, `copy_params_into` safe CPU-offload patch, QwenImage manual planar injection, and the `apply_rotary_emb` compat shim.
- **Added**: `md/NUNCHAKU_PATCH_REMOVAL_PLAN.md` - full inventory of every monkey patch with the remove/keep decision and the evidence measured against nunchaku 1.3.1.post1, the migration plan for QwenImage modulation LoRA to `AWQW4A16Linear.add_lora_delta` / `clear_lora_deltas` before the planar patch can be removed, and the verification plan.
- **Verified**: on ComfyUI 0.50.0 (Python 3.14.11, PyTorch 2.16.0+cu135, RTX 5060 Ti, DynamicVRAM/AIMDO enabled, nunchaku 1.3.1.post1): the startup log shows the updated line without `Patched SVDQW4A4Linear.from_linear`, and the remaining patches (Z-Image fuse lazy-Linear, `fast_disk`, `copy_params_into`, planar, rotary) are applied; Z-Image DiT model load (`NunchakuZImageDiTLoader`, `svdq-fp4_r128-z-image-turbo.safetensors`) completed in 10.04 s (`unet_dtype: torch.bfloat16, manual_cast_dtype: None, svdq_linear_dtype: torch.bfloat16`); a full 1024x1024, 8-step Z-Image-Turbo text-to-image run (euler/simple, cfg 1.0, seed 42) completed in 19.68 s and the output image was visually confirmed normal.
- **Technical Details**: See [v3.0.0 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v3.0.0)

### v2.7.3
- **Fixed**: **a stub module registered in `sys.modules` by another pack no longer aborts this node's whole nunchaku patch pass** - the patch scan walked every entry of `sys.modules` and probed it with `hasattr` / `getattr`. A pack that registers a failing module stub (for example `xformers._C_flashattention`, whose `__getattr__` raises `ImportError("_C_flashattention unavailable")`) made that probe propagate the `ImportError`, because only `AttributeError` is absorbed, and `apply_nunchaku_patch()` stopped after the first two patches with `Error importing/applying Nunchaku monkey patch: _C_flashattention unavailable`.
  - What was lost while that happened, measured on a stub-shaped reproduction: `fuse_to_svdquant_linear` with the lazy-Linear contract, the `copy_params_into` safe CPU-offload copy, the `ZImageModelPatcher` `fast_disk` compat, and the Qwen LoRA planar injection were never applied.
  - Fix: `_module_name()` reads `__name__` through `object.__getattribute__`, so a module-level `__getattr__` is never triggered; `_is_stub_module()` skips the `xformers` / `flash_attn` namespaces, which are never a patch target; `_safe_target_getattr()` treats `AttributeError`, `ImportError` and `TypeError` as "absent" instead of letting them escape. The fuse-Linear scan and the `ZImageModelPatcher` scan both use them.
  - Measured after the change, with the same stub registered first: `apply_nunchaku_patch()` returns `True`, and `fuse_to_svdquant_linear`, `copy_params_into`, the `fast_disk` compat and the Qwen planar injection all install.
  - Scope: `patches/nunchaku_patch.py` only. The pack that registers the stub is untouched, and the nunchaku package and its kernels are not modified.
- **Technical Details**: See [v2.7.3 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.7.3)

### v2.7.2
- **Fixed**: **every shipped source is ASCII now, and the pack rescues sources that were re-saved in a legacy code page** - a `.py` file that an editor or an installer pipeline re-saves as ANSI / cp936 / cp932 / cp1252 is no longer valid UTF-8, so its import dies with `(unicode error) 'utf-8' codec can't decode byte 0xNN` and the pack that owns it fails to load. That is what this node now takes on for any pack, not only for itself. ([Issue #35](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/35))
  - Shipped sources are ASCII only: 20 of the 31 shipped `.py` / `.js` files carried 239 non-ASCII characters (emoji in log strings, box drawing, arrows, widget-name prefixes). All of them are replaced with ASCII (`[i]`, `[OK]`, `[X]`, `[warn]`, `[box]`, `[reload]`, `[tool]`, `-`, `->`, `<-`, `+`/`-`/`|`, `delta`, `OK`), the strength arrows of the V1 stacks are drawn as canvas triangles instead of the `U+25B6` / `U+25C0` glyphs, and the widget names no longer carry an emoji prefix. Measured after the change: 0 non-ASCII bytes in all 31 shipped files, `compile` clean on 23 `.py`, `node --check` clean on 8 `.js`.
  - Why ASCII is the fix: ASCII bytes survive every code-page conversion, so a file re-saved as ANSI stays byte-identical. The pack can no longer be broken by the user's editor.
  - Source rescue at prestartup: `prestartup_script.py` wraps `SourceFileLoader.get_code` and the `source_to_code` of the class that defines it, and only intervenes when the stock decode fails. It retries the local code page, then `cp936`, `cp932`, `cp1252`, `big5`, `shift_jis`, `latin-1`, and logs the file name, the offset of the first invalid byte and the code page it used - nothing is silenced. Measured: a cp936-saved module, a cp936-saved submodule of a package, and a loader that overrides `get_code` (the shape ComfyUI's governance loader has) all load; a genuine `SyntaxError` is still raised; the install is idempotent.
  - No cost on the normal path: the stock loader runs first, byte for byte, `.pyc` caching included. The hook is disabled with `HSWQ_NO_ENCODING_RESCUE=1`, and disabling it is logged too.
  - Caveat, stated because it is real: a rescued file keeps its bytes; text that the code page could not represent was already replaced when the file was saved, so the rescued text can differ from the author's original. The log says so.
- **Technical Details**: See [v2.7.2 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.7.2)

### v2.7.1
- **Fixed**: `prestartup_script.py` no longer imports `torch` - the module-level `import torch` in `patches/nunchaku_patch.py` is gone and `apply_qwen_image_apply_rotary_emb_compat()` arms the alias through an import hook instead of importing `comfy.ldm`. ComfyUI therefore no longer logs `WARNING: Potential Error in code: Torch already imported` because of this node (measured: `torch=False comfy=False` after the prestartup pass). ([Issue #53](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/53), [Issue #51](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/51))
  - The hook applies the alias the moment `comfy.ldm.qwen_image.model` is imported, and immediately when that module is already in `sys.modules`. The three skip gates (already shimmed / ComfyUI exports the symbol natively / ComfyUI-nunchaku no longer imports it) are unchanged.
  - On ComfyUI 0.46.0 the second gate still wins: `apply_rotary_emb compat skipped: ComfyUI already exports apply_rotary_emb`, so no alias is installed.
- **Removed**: the `logging` filter that hid that warning (`_TorchPreimportWarningFilter`, `suppress_torch_preimport_warning`, `QWENIMAGE_SUPPRESS_TORCH_WARNING`). The message is no longer suppressed anywhere - it disappeared because the import no longer happens.
- **Technical Details**: See [v2.7.1 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.7.1)

### v2.7.0
- **Added**: `patches/transformers_qwen_vl_docstring_patch.py` and its `prestartup_script.py` wiring are restored for users who have not updated transformers - releases older than 5.23 still print `[ERROR] ... loss/logits ... but not documented` when `qwen3_vl` / `qwen2_5_vl` are imported, and those users need the guard.
  - v2.6.9 removed the patch on the evidence that transformers 5.23.0 no longer merges the parent docs through `ModelOutputArgs`. That evidence holds for 5.23.0 and later only; older releases still merge, so the two `[ERROR]` lines still appear there.
  - Behaviour on new stacks is unchanged: both gates are back, the import probe runs in a subprocess, and nothing is installed when the import is clean (transformers 5.23.0: 0 `[ERROR]` lines on stdout and 0 on stderr).
  - Cost on new stacks: one subprocess import per start (measured 29.82 s on the development machine) that ends in the skip branch.
- **Technical Details**: See [v2.7.0 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.7.0)

### v2.6.9
- **Removed**: `patches/transformers_qwen_vl_docstring_patch.py` and its `prestartup_script.py` wiring - the Qwen3-VL / Qwen2.5-VL `[ERROR] ... loss/logits ... but not documented` import noise no longer occurs on transformers 5.23.0, so the preventive wrapper is dead weight.
  - Why it is no longer needed: transformers 5.23.0 no longer merges `CausalLMOutputWithPast` docs into a model-specific `ModelOutputArgs` subclass for those modelings - `qwen3_vl` / `qwen2_5_vl` return `CausalLMOutputWithPast` directly and the only custom output class is `BaseModelOutputWithDeepstackFeatures`, so the validation that printed the line never runs.
  - Verified with the patch absent: importing `transformers.models.qwen3_vl.modeling_qwen3_vl` and `transformers.models.qwen2_5_vl.modeling_qwen2_5_vl` emits 0 `[ERROR]` lines on stdout and 0 on stderr.
  - Scope: only the Qwen VL patch was removed; `patches/transformers_image_processor_kwargs_patch.py` (deepseek_vl_hybrid / kimi_k25 / paddleocr_vl) is untouched.
- **Technical Details**: See [v2.6.9 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.6.9)

### v2.6.8
- **Fixed**: `RuntimeError: Expected all tensors to be on the same device, but got mat1 is on cuda:0, different from other tensors on cpu` when a Qwen Image ControlNet runs through `ComfyQwenImageWrapper` on repeated executions under ComfyUI v0.44.0.
  - Root cause: ComfyUI v0.44.0 keeps weights in their file form until a module takes part in the core weight-supply contract. Qwen Image ControlNet calls `base_model.img_in()` directly and bypasses the wrapper's forward pass, so those modules never joined the contract and the linear received a CUDA input against a CPU weight (`comfy/ldm/qwen_image/controlnet.py:151`).
  - Fix: `ComfyQwenImageWrapper.__init__` now opts the five module attributes that ControlNet borrows (`img_in`, `txt_in`, `txt_norm`, `time_text_embed`, `pe_embedder`) and their children into the cast contract. Modules outside that set are untouched, and modules already opted in are left as-is.
  - Verified: with the contract disabled the same `RuntimeError` reproduces; with it enabled the layer returns a CUDA result (`maxdiff` 0.0 against the identity weight), and modules outside the five attributes keep `comfy_cast_weights = False`.
- **Technical Details**: See [v2.6.8 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.6.8)

### v2.6.7
- **Fixed**: `TypeError: ZImageModelPatcher.__init__() got an unexpected keyword argument 'fast_disk'` on every `model.clone()` with a Nunchaku Z-Image model under ComfyUI >= 0.38 (e.g. the EasyCache node calls `model.clone()` during sampling; seen after upgrading to ComfyUI v0.38.1).
  - Root cause: ComfyUI v0.38 `ModelPatcher.clone()` now always passes `fast_disk=` when re-instantiating the patcher subclass, while upstream ComfyUI-nunchaku (development stopped) declares only `(model, load_device, offload_device, size, weight_inplace_update)` on `ZImageModelPatcher.__init__`. The failed clone also produced a follow-up `AttributeError: 'ZImageModelPatcher' object has no attribute 'pinned'` from half-constructed objects at GC time.
  - Fix: `patches/nunchaku_patch.py` now provides `apply_nunchaku_zimage_fast_disk_patch()` - an in-memory runtime wrapper that lets `ZImageModelPatcher.__init__` accept and store `fast_disk`, leaving the nunchaku package files 100% untouched. It is idempotent (tagged wrapper), a no-op if a future nunchaku build already declares the parameter, and discovers the class through a `sys.modules` scan only (never re-importing, so the class actually used by ComfyUI is the one patched); load-order races are covered by the existing retry timer alongside the fuse-patch.
  - Verified: v0.38-style construction passes in isolation (fast_disk stored, `svdq_backup`/`pinned` intact, legacy calls unaffected), and the full mixed workflow (HSWQ ConvRot NVFP4 UNet + INT8 ControlNet patches + EasyCache clone) now runs end to end without errors.
- **Technical Details**: See [v2.6.7 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.6.7)

### v2.6.6
- **Removed**: `patches/rgthree_logo_route_guard.py` - the self-defense guard for rgthree-comfy's logo route is no longer needed, now that [rgthree-comfy#763](https://github.com/rgthree/rgthree-comfy/pull/763) (contributed by ussoewwin) is merged upstream; the matching import / call block was also removed from `__init__.py`.
  - The guard only validated the markup rgthree fetches for its logo and fell back to the bundled SVG when the response was not SVG; with the upstream fix in place (already present in the installed rgthree-comfy as commit `17f1848`), it is redundant.
  - Nothing else changed: no other patch, module or node behaviour is affected (verified - no remaining references to the removed patch anywhere in the code base, and the syntax check passes).
- **Technical Details**: See [v2.6.6 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.6.6)

### v2.6.5
- **Fixed**: V1 LoRA stack nodes (`NunchakuQwenImageLoraStackV1`, `NunchakuZImageTurboLoraStackV1`) lost their row interactions once the ComfyUI frontend began adopting custom widgets into concrete classes: right-click row hit detection, the custom 4-item menu (toggle / move up / move down / remove), row reordering, and the row cleanup on workflow load all stopped working.
  - Root cause: widget adoption keeps the same widget object but replaces its prototype (`adoptConcreteWidget`), so `w instanceof NunchakuLoraWidget` became permanently `false`; the four checks in `js/z_qwen_lora_dynamic_v1.js` and `js/zimageturbo_lora_dynamic_v1.js` therefore never matched.
  - Fix ([PR #54](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/pull/54), contributed by DrJKL): use each node's existing live `loraWidgets` membership as the identity contract instead of `instanceof` - 4 lines per file, with no persisted branding and no new state. Behaviour is unchanged on frontends that do not perform widget adoption.
  - Scope: widget adoption exists from ComfyUI_frontend v1.53.3 onward (upstream tracking issue [Comfy-Org/ComfyUI_frontend#17817](https://github.com/Comfy-Org/ComfyUI_frontend/issues/17817)). The V2/V3/V4 stacks and `widgethider.js` were verified unaffected.
- **Technical Details**: See [v2.6.5 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.6.5)

### v2.6.4
- **Added**: Self-defense guard for rgthree-comfy's logo routes - `patches/rgthree_logo_route_guard.py` validates the markup rgthree caches from `tool.comfy.Icon` and falls back to rgthree's bundled logo when the response is not SVG (a proxy / captive portal / CDN error page).
  - Without validation, `str.format()` in `rgthree-comfy/py/server/routes_config.py:get_logo` raised `ValueError: unexpected '{' in field name` for every request (the bad payload is cached until restart), and stopping the exception alone served the error page as the logo.
  - Applied when `routes_config` is already imported and again on `PromptServer` startup, since the UI requests the logo before any prompt runs. A valid SVG payload is passed through untouched.
- **Removed**: `patches/sam3_seg_features_scalp_patch.py` - upstream Comfy-Org/ComfyUI PR #15979 is merged and present in ComfyUI v0.35.0+, so this parity patch was inert dead weight (removal is scoped to that patch only).
- **Docs**: Technical guide added at `md/RGTHREE_LOGO_GUARD_AND_SAM3_PATCH_REMOVAL.md`.
- **Technical Details**: See [v2.6.4 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.6.4)

### v2.6.3
- **Added**: Upstream compatibility patch for SAM3 (Segment Anything 3) non-multiplex checkpoints — `patches/sam3_seg_features_scalp_patch.py` fixes **empty / near-black masks** when running SAM3 with text prompts.
  - Root cause: ComfyUI's `SAM3Detector._detect` passes all 4 FPN levels to `SegmentationHead` while `scalp=1` keeps only 3 for the encoder; the head then replaces the smallest 36px level with a spatially-wrong crop of `encoder_visual`, biasing all mask logits negative.
  - Fix: the patch pre-scales the inputs and temporarily sets `self.scalp = 0` while calling the original `_detect`, so the segmentation head receives the same levels as the encoder.
  - **Inert when the upstream fix is merged** (Comfy-Org/ComfyUI PR #15979) and a **no-op** for multiplex models (SAM3.1, scalp=0).
- **Technical Details**: See [v2.6.3 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.6.3)

### v2.6.2
- **Fixed**: `AssertionError: assert not hasattr(md, "wtscale")` and `AttributeError: 'SVDQW4A4Linear' object has no attribute 'wtscale'` during Nunchaku CPU Offload parameter copying (`copy_params_into`).
  - Nunchaku's `CPUOffloadManager` alternates between two GPU ping-pong buffers (`buffer_blocks`) created by deepcopying Block 0.
  - When transferring subsequent blocks where source modules do not contain quantized `wtscale` attributes (e.g. non-quantized layers, LoRA injected modules, or USDU tiled sampling), upstream `assert not hasattr(md, "wtscale")` failed because the recycled GPU buffer retained stale `wtscale` attributes from previous iterations.
  - `patches/nunchaku_patch.py` now provides an in-memory runtime monkey patch (`apply_nunchaku_copy_params_patch`) replacing `copy_params_into` in both `nunchaku.utils` and `nunchaku.models.utils`.
  - The patch uses **key-matched parameter/buffer copying** (`named_parameters`, `named_buffers`, `named_modules`) to eliminate misalignment from LoRA layers, safely synchronizes `wtscale` when present, and sets valid defaults (`1.0` for nvfp4, `None` for int4) when absent without attribute deletion (`delattr`), leaving `site-packages` 100% clean.
- **Docs**: English technical guide added at `md/NUNCHAKU_OFFLOAD_WTSCALE_ASSERTION_FIX.md`.
- **Technical Details**: See [v2.6.2 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.6.2) for complete explanation

### v2.6.1
- **Documented**: LoRA-type ControlNet is **not usable** with Nunchaku Qwen Image (e.g. `qwen_image_union_diffsynth_lora.safetensors`). Investigation results:
  - This LoRA (Comfy-Org's Qwen-Image-DiffSynth-ControlNets, originally DiffSynth-Studio's Qwen-Image-In-Context-Control-Union) is a full rank-64 LoRA over all 60 transformer blocks with **no control-injection machinery**; the condition must be injected externally as reference-latent (ref) tokens.
  - **ref-concat** (`index` / `index_timestep_zero`) produces a **double-structure artifact** (the ref image is drawn as an inner picture) on Nunchaku Qwen Image.
  - **isolated kv_cache injection** (Krea2 openpose style) does **not steer generation at all** with this LoRA.
  - The double-structure artifact is **not Nunchaku-specific**: even with a standard bf16 Qwen Image model, this LoRA draws the inner small picture (bf16 additionally renders the outer picture; Nunchaku does not).
- **Recommended**: For Nunchaku Qwen Image, use a **standard (non-model-patch) ControlNet**, e.g. Alibaba's [Qwen-Image-2512-Fun-Controlnet-Union](https://huggingface.co/alibaba-pai/Qwen-Image-2512-Fun-Controlnet-Union), via ComfyUI's normal Apply ControlNet flow.
- **Docs**: README "Known Limitations" updated with detailed technical background for **model-patch type** and **LoRA-type** ControlNet on Nunchaku Qwen Image.
- **Technical Details**: See [v2.6.1 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.6.1) for complete explanation

### v2.6.0
- **Changed**: ControlNet node renamed from `NunchakuQI&ZITDiffsynthControlnet` to **`Nunchaku ZI Diffsynth Controlnet&Krea2 LoRA ControlNet`** (internal class name unchanged: `NunchakuQwenImageDiffsynthControlnet`, so existing workflows load without modification).
- **Clarified supported model scope**:
  - **Z-Image-Turbo (ZI) route**: supports **Nunchaku** (quantized) and all non-quantized / quantized Z-Image models.
  - **Qwen Image (QI) route**: supports all **non-Nunchaku** Qwen Image models (both non-quantized and quantized, e.g. HSWQ ConvRot INT8). **Nunchaku Qwen Image is NOT supported** by the DiffSynth route - the quantized hidden-state scale mismatch produces broken output. Use a standard bf16 Qwen Image model for the QI route, or Nunchaku Z-Image-Turbo for the ZI route.
- **Fixed**: Route classification now recognizes the standard (non-Nunchaku) `QwenImageTransformer2DModel` and routes it to the `qwenimage_standard` path, so DiffSynth ControlNet works correctly with standard bf16 Qwen Image models.
- **Docs**: README (EN + ZH) updated - node image, accurate supported-scope notation, and usage notes.
- **Technical Details**: See [v2.6.0 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.6.0) for complete explanation

### v2.5.9
- **Fixed**: ComfyUI startup `[ERROR]` noise from Hugging Face `transformers` `@auto_docstring` - 13 "but not documented" lines for `DeepseekVLHybridImageProcessorKwargs` (`high_res_size`), `Kimi_K25ImageProcessorKwargs` (`merge_size`) and `PaddleOCRVLImageProcessorKwargs` (`min_pixels` / `max_pixels`). Upstream TypedDict docstrings fail validation: a stray leading space hides `high_res_size`, the kimi docstring documents `merge_kernel_size` instead of `merge_size`, and paddleocr never documents `min_pixels` / `max_pixels`.
- **Non-invasive fix**: No `site-packages` edits. `prestartup_script.py` wraps `get_args_doc_from_source` in-process (same design as the v2.4.7 CausalLM docstring patch) so the four fields resolve through the fallback source dict.
- **Upstream auto-disable (fully automatic)**: On every ComfyUI start the patch probes upstream; once `transformers` fixes the docstrings, the patch skips itself. No environment variables or user toggles.
- **Docs**: English technical guide added at `md/TRANSFORMERS_IMAGE_PROCESSOR_KWARGS_DOCSTRING_PATCH.md`.
- **Technical Details**: See [v2.5.9 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.5.9) for complete explanation

### v2.5.8
- **Fixed**: ComfyUI no longer crashes with a Windows fatal "page error" when a precompiled LoRA cache file is damaged on disk (readable header, unreadable data region). `load_precompiled()` now reads the cache as plain bytes instead of using the mmap-based `load_file`, so the same damage surfaces as an ordinary Python `OSError` and the loader falls back to a full re-fuse automatically.
- **Technical Details**: See [v2.5.8 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.5.8) for complete explanation

### v2.5.7
- **Removed**: Legacy node `NunchakuQwenImageLoraStack` ("Nunchaku Qwen Image LoRA Stack (Legacy)") removed from registered node mappings and documentation. Workflows should use `NunchakuQwenImageLoraStackV1`, `V2`, or `V3` instead.
- **Technical Details**: See [v2.5.7 Release Notes](v2.5.7.md) for complete explanation

### v2.5.6
- **Added**: AMD/ROCm compatibility - nunchaku requires NVIDIA CUDA and is unavailable on AMD/ROCm systems. The package now probes nunchaku availability at startup (`_NUNCHAKU_AVAILABLE`) and automatically disables every nunchaku-dependent node (`NunchakuQwenImageLoraLoader/Stack`, `V1`/`V2`/`V3`, `NunchakuZImageTurboLoraStackV1`/`V4`) on such systems; they are no longer registered.
- **Still available on AMD/ROCm**: The nunchaku-independent Krea2 ControlNet nodes remain fully functional - `Krea2ControlNetLoraLoader` and the Krea2 route of `NunchakuQI&ZITDiffsynthControlnet`.
- **Clear errors**: Runtime nunchaku imports are guarded, so legacy workflows get a clear `RuntimeError` ("nunchaku is required...") instead of an obscure `ImportError`. Startup logs a `[ROCm/AMD] nunchaku is not available...` warning when the dependency is missing.
- **Docs**: README (EN + ZH) updated with an AMD / ROCm compatibility section.
- **Technical Details**: See [v2.5.6 Release Notes](v2.5.6.md) for complete explanation

### v2.5.5
- **Added**: Krea2 **openpose** ControlNet LoRA support (`krea2_turbo_openpose_controlnet.safetensors`) in `NunchakuQI&ZITDiffsynthControlnet`.
- **Exclusive routing**: The Krea2 route now auto-detects the control sub-type from the LoRA file - **depth** (`first.weight` expansion) vs **openpose** (pure block LoRA). The openpose branch is fully isolated from the existing depth / Qwen Image / Z-Image / Nunchaku routes; no existing behavior is changed.
- **Native reference-latent conditioning**: The pose image is VAE-encoded and injected as a native Krea2 reference latent (`index_timestep_zero`) - the conditioning pathway the openpose control LoRA was trained against (256 block patches, rank 32, on all 28 DiT blocks + txtfusion layerwise/refiner blocks).
- **New `use_kv_cache` option** (default `True`): isolated reference K/V mode - one t=0 reference pass precomputes every block's K/V, injected as extra attention keys each step. Matches the ai-toolkit kv_cache training convention used by the reference workflow. Set to `False` to fall back to stock joint-mode refs.
- **Docs**: README (EN) and Chinese README updated with dedicated Krea2 Depth Control and Krea2 OpenPose Control sections.
- **Technical Details**: See [v2.5.5 Release Notes](v2.5.5.md) for complete explanation


### v2.5.3
- **Changed**: Partial adoption of the PR #52 merge plan.
- **Technical Details**: See [v2.5.3 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.5.3) for complete explanation

### v2.5.2
- **Fixed**: Suppressed the cosmetic ComfyUI startup warning `WARNING: Potential Error in code: Torch already imported, torch should never be imported before this point.` ([Issue #53](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/53)). The warning fires because the mandatory `apply_rotary_emb` prestartup shim must import `comfy.ldm` modules that import `torch` at module level (all CUDA env setup already ran, so it is harmless). A one-shot root-logger filter installed early in `prestartup_script.py` drops only that single message and lets every other log through. Opt out with `QWENIMAGE_SUPPRESS_TORCH_WARNING=0`.
- **Technical Details**: See [v2.5.2 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.5.2) for complete explanation

### v2.5.1
- **Added**: Krea2 depth ControlNet LoRA support via `Krea2ControlNetLoraLoader` and the Krea2 route in `NunchakuQI&ZITDiffsynthControlnet`. Load a Krea2 depth controlnet-lora file (for example `krea2-depth-control-lora.safetensors`) from the `controlnet` folder, connect its `MODEL_PATCH` output to the controlnet node `model_patch` input, and apply depth conditioning on Krea2 / SingleStreamDiT models.
- **Technical Details**: See [v2.5.1 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.5.1) for complete explanation

### v2.5.0
- **Added**: Revived the previously unregistered `NunchakuQI&ZITDiffsynthControlnet` node.
- **Fixed**: Resolved an issue where ControlNet failed to apply to Nunchaku Qwen Image models due to custom forward loop skipping dynamic resizing.
- **Technical Details**: See [v2.5.0 Release Notes](v2.5.0.md) for complete explanation

### v2.4.7
- **Fixed**: ComfyUI startup `[ERROR] loss` / `[ERROR] logits` messages from Hugging Face `transformers` `@auto_docstring` when importing Qwen3 VL / Qwen2.5 VL `*CausalLMOutputWithPast`. This is **not a defect in this node's LoRA loading logic**. Because it is unclear when Hugging Face will address this upstream, this node absorbs the issue by wrapping `get_args_doc_from_source` inside `prestartup_script.py` only (no `site-packages` edits, no stderr filtering).
- **Upstream auto-disable (fully automatic)**: On every ComfyUI start, the patch probes upstream `ModelOutputArgs` and runs a subprocess Qwen VL import test. Once `transformers` is fixed upstream, the patch **skips itself** automatically on the next start. **No environment variables or user toggles** (unlike v2.4.6 `apply_rotary_emb` compat, which still allows `QWENIMAGE_ROTARY_COMPAT` opt-out).
- **Note**: LoRA behavior is unchanged. The root cause is upstream `transformers` Qwen VL `@auto_docstring` validation when those `ModelOutput` classes are imported (often via other custom nodes or workflows).
- **Technical Details**: See [v2.4.7 Release Notes](v2.4.7.md) for complete explanation

### v2.4.6
- **Fixed**: ComfyUI **0.24.x** startup failure when **ComfyUI-nunchaku** imports Qwen Image nodes (`ImportError: cannot import name 'apply_rotary_emb' from 'comfy.ldm.qwen_image.model'`). Adds an early `prestartup_script.py` shim that aliases `apply_rotary_emb` to ComfyUI's `apply_rope1` from this custom node only (no ComfyUI-nunchaku file edits).
- **Technical Details**: See [v2.4.6 Release Notes](v2.4.6.md) for complete explanation

### v2.4.5
- **Added**: Chinese documentation pages under `zhmd/` (README and release notes), with bilingual language switchers on the English and Chinese README and release note pages.
- **Technical Details**: See [v2.4.5 Release Notes](v2.4.5.md) for complete explanation

### v2.4.4
- **Fixed**: Restored v2.2.7 first LoRA duplicate file read elimination in `compose_loras_v2` (regression from v2.3.0 AWQ restructuring). The first LoRA is loaded once and reused in the main loop, cutting duplicate file I/O, deserialization, and key classification by 50% for Qwen Image and Z-Image-Turbo loaders. Fully compatible with the AWQ modulation layer monkey patch.
- **Technical Details**: See [v2.4.4 Release Notes](v2.4.4.md) for complete explanation

### v2.4.3
- **Fixed**: Z-Image / SVDQ crash with ComfyUI deferred (lazy) `Linear` weights (`AttributeError: 'NoneType' object has no attribute 'dtype'`) by patching `SVDQW4A4Linear.from_linear` and `fuse_to_svdquant_linear`, including startup retries for load-order variance.
- **Technical Details**: See [v2.4.3 Release Notes](v2.4.3.md) for complete explanation

### v2.4.2
- **Fixed**: Qwen Image ControlNet (e.g. Fun ControlNet) with Nunchaku Qwen Image model — `ComfyQwenImageWrapper` now exposes `process_img` and forwards ControlNet-required attributes (`patch_size`, `pe_embedder`, `img_in`, `txt_norm`, `txt_in`, `time_text_embed`) to the inner model so Union ControlNet works when the base model is the wrapper.
- **Fixed**: RecursionError when accessing `model_wrapper.model` (e.g. in NunchakuQwenImageLoraStackV3) — `__getattr__` now obtains the inner model via `_modules` instead of `self.model` to avoid infinite recursion.
- **Technical Details**: See [v2.4.2 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.4.2) for complete explanation

### v2.4.1
- **Added**: Nunchaku Z-Image-Turbo LoRA Stack V1 with rgthree-style UI - Same layout as Qwen Image LoRA Stack V1: toggle, LoRA name, and strength per row. For official Nunchaku Z-Image loader only. Uses compose_loras_v2. Does not work properly with ComfyUI Nodes 2.0; when using with Nodes 2.0, pressing F5 to refresh will reflect changes.
- **Related Issues**: [Issue #12](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/12) - Request for better LoRA option (rgthree-style UI), [Issue #36](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/36) - Request for enabling/disabling LoRA function

### v2.4.0
- **Added**: Nunchaku Qwen Image LoRA Stack V1 with rgthree-style UI - Clean, minimalist interface inspired by Power Lora Loader (rgthree-comfy). Toggle, LoRA name, and strength per row.
- **Merged**: [PR #49](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/pull/49) - feat(qwen_lora): add Nunchaku Qwen Image LoRA Stack V4 with rgthree-style UI (proposed by [avan06](https://github.com/avan06))
- **Note**: Does not work properly with ComfyUI Nodes 2.0. Use the standard (LiteGraph) canvas.
- **Related Issues**: [Issue #12](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/12) - Request for better LoRA option (rgthree-style UI), [Issue #36](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/36) - Request for enabling/disabling LoRA function
- **Technical Details**: See [v2.4.0 Release Notes](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/releases/tag/v2.4.0) for complete explanation
