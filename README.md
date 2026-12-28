# ComfyUI-Nunchaku QwenImage/ZImageTurboLoraStack&Multi ControlNet Loader

<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="zhmd/README.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

A ComfyUI custom node for loading and applying LoRA (Low-Rank Adaptation) to Nunchaku Qwen Image and Z-ImageTurbo models, plus a Krea2 depth/openpose ControlNet LoRA loader. ComfyUI Nodes 2.0 compatible. **Requires Nunchaku 1.3.1+ and ComfyUI-Nunchaku 1.2.0+ for v4 functionality.**

> [!IMPORTANT]
> ### 🚨 Unofficial nunchaku release — compatibility patches are being phased out
>
> - **🧩 Patches were workarounds:** Several nunchaku issues have so far been absorbed by patches in this node in the hope that the upstream project would eventually be updated.
> - **⚠️ Not the proper design:** Such patching imposes a heavy maintenance burden, and patches carry the risk of affecting the behavior of ComfyUI as a whole.
> - **🎯 Fixes belong in Nunchaku itself:** Such fixes properly belong in the Nunchaku loader itself and the Nunchaku library itself.
> - **🔧 Library first, patches out in stages:** Since upstream updates can no longer be expected, the library is being developed independently first, and the patches will be removed in stages.
> - **🐍 Python 3.13+ only:** Even considering the burden of distributing the library, Python 3.12 and earlier environments cannot be supported.
> - **🔥 Latest PyTorch only:** As with Python, multiple PyTorch versions cannot be supported; only the latest PyTorch version at that time is supported.
> - **📦 First step:** The unofficial nunchaku library is published on [Hugging Face](https://huggingface.co/ussoewwin/Nunchaku-Unofficial), and the minimum Python version guaranteed to work is **Python 3.13+**.
> - **🤝 If official updates resume:** We promise to merge back into the official upstream again and maintain consistency across the project as a whole.

## How to install

> **Manual installation of nunchaku 1.3.1 (unofficial fork) is required.** This node pack relies on the fixes included in nunchaku 1.3.1+, and its prebuilt wheels are distributed on [Hugging Face](https://huggingface.co/ussoewwin/Nunchaku-Unofficial).

### 1. Install nunchaku 1.3.1 manually

Requirements: Python 3.13+ and PyTorch 2.16.0+cu135 (CUDA 13.5). Pick the wheel matching your OS and Python version (v1.3.1.post1):

**Windows, Python 3.14 (ComfyUI portable):**
```bat
.\python_embeded\python.exe -m pip install https://huggingface.co/ussoewwin/Nunchaku-Unofficial/resolve/main/nunchaku-1.3.1.post1+cu13.5torch2.16-cp314-cp314-win_amd64.whl
```

**Windows, Python 3.13:**
```bat
.\python_embeded\python.exe -m pip install https://huggingface.co/ussoewwin/Nunchaku-Unofficial/resolve/main/nunchaku-1.3.1.post1+cu13.5torch2.16-cp313-cp313-win_amd64.whl
```

**Linux, Python 3.14:**
```bash
pip install https://huggingface.co/ussoewwin/Nunchaku-Unofficial/resolve/main/nunchaku-1.3.1.post1+cu13.5torch2.16-cp314-cp314-linux_x86_64.whl
```

**Linux, Python 3.13:**
```bash
pip install https://huggingface.co/ussoewwin/Nunchaku-Unofficial/resolve/main/nunchaku-1.3.1.post1+cu13.5torch2.16-cp313-cp313-linux_x86_64.whl
```

For a virtual environment, use the environment's pip for the same wheel URL instead of `python_embeded`.

### 2. Install ComfyUI-nunchaku 1.2.0+

Install or update the plugin from [ComfyUI-nunchaku](https://github.com/nunchux-ai/ComfyUI-nunchaku).

### 3. Install this node pack

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader.git
```

Restart ComfyUI after installation.

## Source

This LoRA loader was extracted and modified from GavChap's fork:
- **Original Fork**: [GavChap/ComfyUI-nunchaku (qwen-lora-suport-standalone branch)](https://github.com/GavChap/ComfyUI-nunchaku/tree/qwen-lora-suport-standalone)
- **Extraction**: LoRA functionality was extracted from the full fork to create an independent custom node
- **Integration**: Modified to work with the official ComfyUI-nunchaku plugin

## Upgrade Guide for v1.57 and Earlier Users

If you have v1.57 or earlier installed with integration code in ComfyUI-nunchaku's `__init__.py`, see [UPGRADE_GUIDE_V1.57.md](md/UPGRADE_GUIDE_V1.57.md) for detailed upgrade instructions.

## Usage

### Debug logs (optional)

By default, detailed debug logs are **muted**. If you want detailed debug output (Key Diffusion / key mapping inspection, `[APPLY]`, `[AWQ_MOD]`, etc.), set the environment variable `nunchaku_log=1` before starting ComfyUI.

### Available Nodes

- **NunchakuQwenImageLoraLoader**: Single LoRA loader

<img src="images/single_loader.png" alt="NunchakuQwenImageLoraLoader: Single LoRA loader" width="400">

- **NunchakuQwenImageLoraStackV1**: Multi LoRA stacker with rgthree-style UI
  - Clean, minimalist design inspired by [Power Lora Loader (rgthree-comfy)](https://github.com/rgthree/rgthree-comfy). Toggle, LoRA name, and strength per row.
  - ⚠️ **Note**: Does **not** work properly with ComfyUI Nodes 2.0. Use the standard (LiteGraph) canvas.
  - ⚠️ **When using with ComfyUI Nodes 2.0, pressing F5 to refresh will reflect changes.**

<img src="images/qiv1_stack.png" alt="NunchakuQwenImageLoraStackV1: Multi LoRA stacker with rgthree-style UI" width="400">

- **NunchakuQwenImageLoraStackV2**: Multi LoRA stacker with dynamic UI - ComfyUI Nodes 2.0 (Beta) compatible
  - **AWQ Modulation Layer Support**: Includes experimental support for applying LoRA to AWQ quantized modulation layers (`img_mod.1` / `txt_mod.1`) via the "Apply AWQ Mod" toggle. This feature uses Runtime Monkey Patch with Manual Planar Injection to fix noise issues. ⚠️ **Warning**: **This is an experimental feature currently implemented only in V2 nodes.** If no issues are found, this feature will be applied to V1 and V3 nodes as well.

<img src="images/qiv2_stack.png" alt="NunchakuQwenImageLoraStackV2: Multi LoRA stacker with dynamic UI - ComfyUI Nodes 2.0 (Beta) compatible" width="400">

- **NunchakuQwenImageLoraStackV3**: Multi LoRA stacker with dynamic UI - ComfyUI Nodes 2.0 (Beta) compatible
  - **AWQ Modulation Layer Support**: AWQ quantized modulation layers (`img_mod.1` / `txt_mod.1`) LoRA application is **always enabled** (no switch needed). This feature uses Runtime Monkey Patch with Manual Planar Injection to fix noise issues. ✅ **V3 nodes always apply AWQ modulation layer LoRA by default.**

<img src="images/qiv3_stack.png" alt="NunchakuQwenImageLoraStackV3: Multi LoRA stacker with dynamic UI - ComfyUI Nodes 2.0 (Beta) compatible" width="400">

- **NunchakuZImageTurboLoraStackV1**: Z-Image-Turbo LoRA stacker with rgthree-style UI
  - Clean, minimalist design inspired by [Power Lora Loader (rgthree-comfy)](https://github.com/rgthree/rgthree-comfy). Toggle, LoRA name, and strength per row. For official Nunchaku Z-Image loader only. Uses compose_loras_v2.
  - ⚠️ **Note**: Does **not** work properly with ComfyUI Nodes 2.0. Use the standard (LiteGraph) canvas.
  - ⚠️ **When using with ComfyUI Nodes 2.0, pressing F5 to refresh will reflect changes.**

<img src="images/zitlorav1.png" alt="NunchakuZImageTurboLoraStackV1: Z-Image-Turbo LoRA stacker with rgthree-style UI" width="400">

- **NunchakuZImageTurboLoraStackV4**: Z-Image-Turbo LoRA stacker with dynamic UI - Standard ComfyUI LoRA loader format (CLIP input/output) - ComfyUI Nodes 2.0 compatible

<img src="images/zitv4_stack.png" alt="NunchakuZImageTurboLoraStackV4: Z-Image-Turbo LoRA stacker with dynamic UI - Standard ComfyUI LoRA loader format (CLIP input/output) - ComfyUI Nodes 2.0 compatible" width="400">

- **Nunchaku ZI Diffsynth Controlnet&Krea2 LoRA ControlNet** (class: `NunchakuQwenImageDiffsynthControlnet`): DiffSynth ControlNet support node.
  - **Z-Image-Turbo (ZI) route**: supports **Nunchaku** (quantized) and all non-quantized / quantized Z-Image models.
  - **Qwen Image (QI) route**: supports all **non-Nunchaku** Qwen Image models (both non-quantized and quantized, e.g. HSWQ ConvRot INT8). **Nunchaku Qwen Image is NOT supported** by the DiffSynth route (quantized hidden-state scale mismatch produces broken output).
    - For **Nunchaku Qwen Image**, use Alibaba's [Qwen-Image-2512-Fun-Controlnet-Union](https://huggingface.co/alibaba-pai/Qwen-Image-2512-Fun-Controlnet-Union) instead.
    - It is a **standard (non-model-patch) ControlNet**: it works with ComfyUI's normal ControlNet application flow (Apply ControlNet style), so it can be used directly with Nunchaku Qwen Image without this node's DiffSynth route.
  - **Krea2** (depth / openpose): Krea2 control support.

- **Krea2ControlNetLoraLoader**: Krea2 controlnet-lora loader (depth & openpose)
  - Auto-detects the Krea2 control sub-type from the LoRA file: **depth** (`first.weight` expansion route) or **openpose** (pure block LoRA + native reference-latent route). Routing is strictly exclusive.

<img src="png/diffsynth.png" alt="Nunchaku ZI Diffsynth Controlnet&Krea2 LoRA ControlNet" width="420">

### Basic Usage

**For Nunchaku Qwen Image models:**
1. Load your Nunchaku Qwen Image model using `Nunchaku Qwen Image DiT Loader`
2. Add `NunchakuQwenImageLoraLoader` or `NunchakuQwenImageLoraStackV1` / `V2` / `V3` node
3. Select your LoRA file and set the strength
4. Connect to your workflow

**For Nunchaku Z-Image-Turbo models:**
1. Load your Nunchaku Z-Image-Turbo model using `Nunchaku Z-Image DiT Loader` (official ComfyUI-Nunchaku)
2. Add `Nunchaku Z-Image-Turbo LoRA Stack V4` node
3. Connect CLIP input (required in v4)
4. Select your LoRA file and set the strength
5. Connect to your workflow

### Diffsynth ControlNet Usage

1. Load your diffsynth ControlNet model patch using `Model Patch Loader` from [ComfyUI-NunchakuFluxLoraStacker](https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker)
2. The `Model Patch Loader` (`ModelPatchLoaderCustom`) supports CPU offload, allowing you to load ControlNet patches to CPU memory to save VRAM
3. Connect the `MODEL_PATCH` output to the `model_patch` input of `Nunchaku ZI Diffsynth Controlnet&Krea2 LoRA ControlNet` node
4. Connect your **standard (non-Nunchaku) bf16 Qwen Image model**, VAE, and control image (**the DiffSynth route does NOT work with Nunchaku Qwen Image** - use a standard bf16 model, or Nunchaku Z-Image-Turbo for the Z-Image route)
5. Set the ControlNet strength and connect to your workflow
6. **Krea2 control support** (depth & openpose): add `Krea2ControlNetLoraLoader`, select
   your Krea2 controlnet-lora file, then connect its `MODEL_PATCH` output to the `model_patch`
   input of `Nunchaku ZI Diffsynth Controlnet&Krea2 LoRA ControlNet`. The node auto-detects the Krea2 sub-type:
   - **Depth** (e.g. `krea2-depth-control-lora.safetensors`): expanded first-projection route
     with control-latent injection. This is the original Krea2 depth behavior, unchanged.
   - **OpenPose** (e.g. `krea2_turbo_openpose_controlnet.safetensors`): pure block-LoRA route on
     `diffusion_model.blocks` + `diffusion_model.txtfusion` (layerwise/refiner), with the pose
     image injected as a native Krea2 reference latent (`index_timestep_zero`). Keep
     `use_kv_cache` enabled (default) - this matches the ai-toolkit kv_cache training
     convention the openpose control LoRA was trained with.

### Krea2 Control (Depth & OpenPose)

`Nunchaku ZI Diffsynth Controlnet&Krea2 LoRA ControlNet` auto-detects the Krea2 control sub-type from the loaded
LoRA file and applies a dedicated, self-contained route - no external nodes required.

#### Krea2 Depth Control

1. Load the depth control LoRA with `Krea2ControlNetLoraLoader` (e.g. `krea2-depth-control-lora.safetensors`)
2. Connect its `MODEL_PATCH` to `Nunchaku ZI Diffsynth Controlnet&Krea2 LoRA ControlNet`'s `model_patch`
3. Connect your Krea2 model, VAE and the depth image; set `strength`

**How it works:**
- The depth LoRA provides an expanded first projection (2x input channels). It is injected
  through a runtime `_Krea2FirstProjection` shim scaled by `strength`
- Block LoRA patches (rank 64) are applied to the DiT blocks
- The depth image is VAE-encoded and fed into the expanded first projection so depth
  conditions the generation from the very first layer

#### Krea2 OpenPose Control

The `krea2_turbo_openpose_controlnet.safetensors` control LoRA is applied through a dedicated,
self-contained route in `Nunchaku ZI Diffsynth Controlnet&Krea2 LoRA ControlNet`:

1. Load the openpose control LoRA with `Krea2ControlNetLoraLoader`
2. Connect its `MODEL_PATCH` to `Nunchaku ZI Diffsynth Controlnet&Krea2 LoRA ControlNet`'s `model_patch`
3. Connect your Krea2 model, VAE and the pose image; set `strength`
4. Keep `use_kv_cache = True` (default) for the isolated reference K/V mode

**How it works:**
- 256 block LoRA patches (rank 32) applied to all 28 DiT blocks plus the txtfusion
  layerwise/refiner blocks
- The pose image is VAE-encoded and injected as a native Krea2 reference latent
  (`index_timestep_zero`), the conditioning pathway this control LoRA was trained against
- `use_kv_cache` runs one t=0 reference pass that precomputes every block's K/V and injects
  them as extra attention keys each step (no per-step ref tokens in the sequence)

**Exclusivity:** the Krea2 route is sub-classified strictly (depth vs openpose) and the whole
Krea2 branch is fully isolated from the Qwen Image / Z-Image / Nunchaku routes - existing
workflows using those routes are unaffected.

*Reference: ostris' `comfyui-krea2-ostris-edit` TextEncode node and pysssss'
`krea2_controlnet_pose.json` workflow were used as reference; this repository implements the
same pose-control effect standalone.*

## Features

- **Easy Installation**: Simple git clone installation
- **Independent Operation**: No integration code required (v1.60+)
- **Automatic Node Discovery**: ComfyUI automatically loads the custom node
- **Error Handling**: Comprehensive error checking and user feedback
- **Issue #1 Fixed**: Resolved [ComfyUI\custom_nodes not found error](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/1) with improved path detection (thanks to @mcv1234's solution)
- **Issue #2 Fixed**: Fixed UTF-8 encoding error causing `SyntaxError: (unicode error)` by using dedicated Python script for proper UTF-8 encoding (thanks to @AHEKOT's bug report)
- **Issue #3 Fixed (v1.4.0)**: Resolved [Node break cached progress error](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/3) by implementing proper IS_CHANGED method with hash-based change detection (thanks to @AHEKOT's bug report)
- **Issue #10 Fixed**: Added portable ComfyUI support with embedded Python detection ([Issue #10](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/10)) - **Special Thanks**: This crucial feature was suggested by @vvhitevvizard, who identified the need for embedded Python support in portable ComfyUI installations. Without this suggestion, portable ComfyUI users would not have been able to use this LoRA loader.
- **PR #48 Merged (v2.3.8)**: Improved PEFT format LoRA detection and added safety skip logs ([PR #48](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/pull/48)) - **Special Thanks**: We are deeply grateful to [@avan06](https://github.com/avan06) for identifying and fixing a critical mapping defect that caused PEFT format LoRAs to be incorrectly skipped. This fix significantly improves LoRA format compatibility and ensures proper detection of LoRA files created with Hugging Face PEFT library.
- **PR #49 Merged (v2.4.0)**: Added Nunchaku Qwen Image LoRA Stack V1 with rgthree-style UI ([PR #49](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/pull/49)) - **Special Thanks**: We are deeply grateful to [@avan06](https://github.com/avan06) for proposing the clean, minimalist interface inspired by Power Lora Loader (rgthree-comfy). This contribution brings an elegant LoRA row layout with toggle, LoRA name, and strength control. We had long felt the need for such a UI but were unable to implement it with our technical skills; this PR fulfilled that need.
- **PR #54 Merged (v2.6.5)**: Fixed V1 LoRA widget interactions after the ComfyUI frontend began adopting custom widgets into concrete classes ([PR #54](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/pull/54)) - **Special Thanks**: We are deeply grateful to [@DrJKL](https://github.com/DrJKL) for diagnosing and fixing a defect we had completely missed. The frontend keeps the same widget object but replaces its prototype, which silently invalidated the V1 stack's `instanceof NunchakuLoraWidget` checks; this PR replaces them with the node's own live `loraWidgets` membership as the identity contract, restoring right-click row hit detection, the 4-item context menu, row reordering, and the row cleanup on workflow load. It is a minimal 4-line-per-file change, validated against the real frontend with a browser regression test.

## Requirements

- ComfyUI
- ComfyUI-nunchaku plugin (official version, no modification required)
- PyTorch
- Python 3.13+

## Compatibility

This node is designed to work with:
- ComfyUI-nunchaku plugin (official version)
- Nunchaku Qwen Image models
- Standard ComfyUI workflows

### AMD / ROCm Compatibility

**nunchaku requires NVIDIA CUDA and is not available on AMD/ROCm systems.**
On AMD/ROCm (or any machine where the `nunchaku` package cannot be imported), this
custom node automatically detects the missing dependency and adapts:

- **Disabled**: All nunchaku-dependent nodes are **not registered** and will not
  appear in the node list:
  - `NunchakuQwenImageLoraLoader`
  - `NunchakuQwenImageLoraStackV1` / `V2` / `V3`
  - `NunchakuZImageTurboLoraStackV1` / `V4`
- **Still available**: The nunchaku-independent Krea2 ControlNet nodes remain fully
  functional:
  - `Krea2ControlNetLoraLoader` — loads a Krea2 ControlNet LoRA into a `MODEL_PATCH`
  - `NunchakuQwenImageDiffsynthControlnet` — applies the control (the Krea2 route of
    this node does not require nunchaku; the Z-Image / Nunchaku-QwenImage routes are
    only reachable when nunchaku is installed)

At startup, a `[ROCm/AMD] nunchaku is not available...` warning is logged when the
dependency is missing. If a legacy workflow still references a disabled node, you
get a clear `RuntimeError` ("nunchaku is required...") instead of an obscure import
failure.

## Troubleshooting

### Error: "ModuleNotFoundError: No module named 'nunchaku'"

**Problem**: The nunchaku package is not installed.

**Solution**:
1. Install ComfyUI-nunchaku plugin from the official repository
2. Follow the nunchaku installation instructions to install the nunchaku wheel
3. Restart ComfyUI

### Issue #25: ComfyUI 0.4.0+ Model Management Errors
- **Status**: ⚠️ **Environment Dependent** - May require ComfyUI core fixes

For detailed information, see [COMFYUI_0.4.0_MODEL_MANAGEMENT_ERRORS.md](md/COMFYUI_0.4.0_MODEL_MANAGEMENT_ERRORS.md).

- **Related Issues**: 
  - [Issue #25](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/25) - `AttributeError: 'NunchakuModelPatcher' object has no attribute 'pinned'` and deepcopy errors with `model_config`
  - [Issue #33](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/33) - `AttributeError: 'NoneType' object has no attribute 'to'` in `to_safely` method (Fixed in v2.1.0)
  - [ComfyUI Issue #6590](https://github.com/comfyanonymous/ComfyUI/issues/6590) - `'NoneType' object has no attribute 'shape'`
  - [ComfyUI Issue #6600](https://github.com/comfyanonymous/ComfyUI/issues/6600) - `'NoneType' object is not callable` (Loader-related)
  - [ComfyUI Issue #6532](https://github.com/comfyanonymous/ComfyUI/issues/6532) - Crash after referencing models after model unload

### Error: "No module named 'diffusers.models.transformers.transformer_z_image'"

**Problem**: This error occurs when using Qwen-Edit models or Z-Image-Turbo models with an outdated `diffusers` library version.

**Error Message**: `ModuleNotFoundError: No module named 'diffusers.models.transformers.transformer_z_image'`

**Root Cause**: The most likely cause is that the `diffusers` library version is too old and does not include the `transformer_z_image` module, which is required for Z-Image-Turbo model support. When ComfyUI-nunchaku's model loader tries to load Z-Image-Turbo models (or Qwen-Edit models that may be detected as Z-Image format), it attempts to import this module, but it doesn't exist in older `diffusers` versions. This module was added in a later version of `diffusers` to support Z-Image-Turbo models.

**Solution**: Update the `diffusers` library to the latest version:

**If using a virtual environment (venv):**
```bash
pip install --upgrade diffusers
```

**If using ComfyUI's embedded Python:**
```bash
ComfyUI\python_embeded\python.exe -m pip install --upgrade diffusers
```

**How to Verify**: After updating, restart ComfyUI and try loading your model again. The error should be resolved.

**Related Issues**: [Issue #38](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/38), [Issue #40](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/40)

## Known Limitations

### ControlNet on Nunchaku Qwen Image
Nunchaku Qwen Image models **cannot use** either of the two custom ControlNet formats below:

- **Model-patch type ControlNet** (e.g. DiffSynth block-wise ControlNet with `control_block` weights): **not usable**.
  - Reason: the failure is **not** in the ControlNet model itself (the `QwenImageBlockWiseControlNet` decode is correct), but in the **nunchaku W4A4-quantized Qwen Image model's internal hidden-state scale**:
    - The nunchaku `SVDQW4A4Linear` (W4A4, activations also quantized) amplifies hidden states inside each transformer block (measured: `to_qkv` ~29x, MLP ~760x amplification; block output mean ~1.4e5, whereas Z-Image stays at standard scale ~0.3-5).
    - Hidden states also have severely non-uniform **per-channel scales** (channel RMS spread up to ~1500x), caused by accumulated W4A4 group scales.
    - BlockWise ControlNet (`QwenImageBlockWiseControlNet`) is trained for **standard-scale** hidden states. Its residual is ~0.3% of the nunchaku hidden-state magnitude, so the control is effectively invisible; naive residual rescaling breaks the channel structure and produces glitched output.
    - Z-Image is unaffected because its nunchaku implementation (`NextDiT`) keeps hidden states at standard scale.
  - This is a nunchaku Qwen Image limitation (similar to upstream issue #711), not a bug in the ControlNet model itself.
- **LoRA-type ControlNet** (e.g. `qwen_image_union_diffsynth_lora.safetensors`): **not usable**.
  - Background: this LoRA (from Comfy-Org's Qwen-Image-DiffSynth-ControlNets, originally DiffSynth-Studio's Qwen-Image-In-Context-Control-Union) is a full LoRA over all 60 transformer blocks (rank 64 on every attention / MLP / modulation module). It contains **no control-injection machinery** (no `control_img_in`, no `control_blocks`, no `controlnet_x_embedder`), so the condition must be injected externally as reference-latent (ref) tokens.
  - What we tested on Nunchaku Qwen Image:
    - **ref-concat (`index`)**: produces a double-structure artifact — the ref image (the condition) is drawn as an inner picture inside the generated image. The inner picture does follow the canny structure, but the layout is broken (picture-in-picture), so it cannot be used as a proper ControlNet.
    - **ref-concat (`index_timestep_zero`)**: the inner picture becomes a copy of the source image (the edit-style conditioning keeps the ref content too strongly), so canny control is effectively lost.
    - **isolated kv_cache injection** (the Krea2 openpose style): does **not steer generation at all** with this LoRA — the LoRA does not respond to K/V-cached ref conditioning.
  - Note: the double-structure artifact is **not specific to Nunchaku** — even with a standard bf16 Qwen Image model, this LoRA produces an inner small picture (the difference is only that bf16 also renders the outer picture, while Nunchaku does not).
  - Conclusion: neither ref injection style works correctly on Nunchaku Qwen Image. Use a standard (non-model-patch) ControlNet instead (see below).

**Use a standard (non-model-patch) ControlNet instead**, such as Alibaba's [Qwen-Image-2512-Fun-Controlnet-Union](https://huggingface.co/alibaba-pai/Qwen-Image-2512-Fun-Controlnet-Union), which is a standard ControlNet that works with ComfyUI's normal Apply ControlNet flow and can be used directly with Nunchaku Qwen Image.

### LoKR (Lycoris) LoRA Support
- **Status**: ❌ **Not Supported**
- **Issue**: LoRAs in LoKR format (created by Lycoris) are **not supported**.
  - **Important Note**: This limitation applies specifically to **Nunchaku quantization models**. LoKR format LoRAs may work with standard (non-quantized) Qwen Image models, but this node is designed for Nunchaku models only.
  - ⚠️ **Development History**: **We have spent considerable time analyzing the internal structure of LoKR format and performing extensive mapping tests. Despite these efforts, we have not been able to find a successful way to apply LoKR weights to Nunchaku quantization models.** The experimental conversion code has been tested but ultimately disabled due to incompatibility issues.
  - LoKR weights are automatically skipped when detected (experimental conversion code is disabled).
  - Converting to Standard LoRA using SVD approximation (via external tools or scripts) has also been tested and **found to result in noise/artifacts** when applied to Nunchaku quantization models.
- **Conclusion**: At this time, we have not found a way to successfully apply LoKR weights to Nunchaku models. Please use Standard LoRA formats.
- **Supported Formats**:
  - ✅ **Standard LoRA (Rank-Decomposed)**:
    - Supported weight keys:
      - `lora_up.weight` / `lora_down.weight`
      - `lora.up.weight` / `lora.down.weight`
      - `lora_A.weight` / `lora_B.weight`
      - `lora.A.weight` / `lora.B.weight`
    - These are the standard formats produced by Kohya-ss, Diffusers, and most training scripts.
  - ✅ **PEFT Format LoRA** (v2.3.8+):
    - Supported weight keys (examples):
      - `lora_A.default.weight` / `lora_B.default.weight`
      - `lora.up.default.weight` / `lora.down.default.weight`
    - Additional tags between `lora_A`/`lora_B` and `.weight` are supported (e.g. `.default`).
    - These formats are produced by the Hugging Face PEFT library. Support was added in v2.3.8 (PR #48).
  - ❌ **LoKR (Lycoris)**: Not supported (Keys like `lokr_w1`, `lokr_w2`)
  - ❌ **LoHa**: Not supported (Keys like `hada_w1`, `hada_w2`)
  - ❌ **IA3**: Not supported
- **Related Issues**: 
  - [Issue #29](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/29) - LyCORIS / LoKr Qwen Image LoRA not recognized by ComfyUI
  - [Issue #44](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/44) - [MISS] Module found but unsupported/missing proj_down/proj_up (performance slowdown issue fixed in v2.2.8)

### context_refiner and noise_refiner Layer Support
- **Status**: ❌ **Not Currently Supported**
- **Issue**: LoRA keys for `context_refiner` and `noise_refiner` layers are **not currently supported**. These are specialized layers used in Z-Image-Turbo models for refiner functionality.
- **Details**: 
  - ⚠️ **Testing Limitation**: We have not tested LoRAs that contain `context_refiner` and `noise_refiner` layers with actual models. The reason we cannot test them is that **we do not know which LoRAs are in this format**. If we can identify specific LoRAs that contain these layers, we can proceed with testing.
  - Without testing, we cannot determine if correct key mappings are possible for these layers. The current key mapping system does not include mappings for these layers, and they **will not work** at this time.
- **Conclusion**: Support for `context_refiner` and `noise_refiner` layers is not implemented because we have not been able to test LoRAs containing these layers. Even if we test them, it is unknown whether correct key mappings can be determined. Please use LoRAs that target the standard transformer layers only.
- **Related Issues**: 
  - [#41](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/41) - 无法加载context_refiner和noise_refiner层的参数

### RES4LYF Sampler Compatibility Issue
- **Status**: ✅ Fixed in ComfyUI-nunchaku v1.0.2
- **Issue**: Device mismatch errors occurred when using RES4LYF sampler with LoRA ([Issue #7](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/7), [Issue #8](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/8))
- **Fix**: The issue was fixed in [ComfyUI-nunchaku v1.0.2](https://github.com/nunchaku-tech/ComfyUI-nunchaku/releases/tag/v1.0.2) by @devgdovg in PR #600. This fix was implemented in ComfyUI-nunchaku's codebase, not in this LoRA loader.
- **Requirement**: Update to ComfyUI-nunchaku v1.0.2 or later to use RES4LYF sampler with LoRA
- **Related Issues**: 
  - [Issue #7](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/7) - RES4LYF sampler device mismatch error
  - [Issue #8](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/8) - RES4LYF sampler compatibility issue

## Changelog

For the latest updates and detailed release notes (from v2.4.0 onwards), please see [changelog.md](RELEASE_NOTES/changelog.md).

### Previous Releases (v2.3.0 to v2.3.9)

For detailed release notes from v2.3.0 to v2.3.9, please see [RELEASE_NOTES_V2.3.0_TO_V2.3.9.md](RELEASE_NOTES/RELEASE_NOTES_V2.3.0_TO_V2.3.9.md).

This document contains comprehensive information about all bug fixes, features, and technical details for these versions of the project.

### Previous Releases (v1.6.0 to v2.2.8)

For detailed release notes from v1.6.0 to v2.2.8, please see [RELEASE_NOTES_V1.6.0_TO_V2.2.8.md](RELEASE_NOTES/RELEASE_NOTES_V1.6.0_TO_V2.2.8.md).

This document contains comprehensive information about all bug fixes, features, and technical details for these versions of the project.

### Previous Releases (v1.0.0 to v1.57)

For detailed release notes from v1.0.0 to v1.57, please see [RELEASE_NOTES_V1.0.0_TO_V1.57.md](RELEASE_NOTES/RELEASE_NOTES_V1.0.0_TO_V1.57.md).

This document contains comprehensive information about all bug fixes, features, and technical details for earlier versions of the project.

## License

This project is licensed under the MIT License
