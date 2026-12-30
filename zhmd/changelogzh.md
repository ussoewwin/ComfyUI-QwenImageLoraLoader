<table align="center">
  <tr>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/blob/main/RELEASE_NOTES/changelog.md"><font color="#4b5563"><b>EN</b></font></a></td>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>中文</b></font></td>
  </tr>
</table>

### v3.0.5 (最新)
- **已移除**：`ImageProcessorKwargs` docstring 补丁（`patches/transformers_image_processor_kwargs_patch.py`，262 行）及其 `prestartup_script.py` 接线（22 行：`_IP_KWARGS_PATCH_PATH` 常量与加载并应用它的 `try` 块）。该补丁针对的是 transformers 5.15.x 的 docstring 拼写问题（`DeepseekVLHybridImageProcessorKwargs` 中的 `high_res_size`、`Kimi_K25ImageProcessorKwargs` 中的 `merge_size`、`PaddleOCRVLImageProcessorKwargs` 中的 `min_pixels`/`max_pixels`），在 v3.0.3 时因上游尚未修复而保留。本节点包要求的非官方 nunchaku `1.3.1.post1`/`1.3.1.post2` 声明依赖 `transformers>=5.27.1`（已在 `1.3.1.post2+cu13.5torch2.16` 的 `Requires-Dist` 中核实），而在 `transformers` 5.27.1 中这四个字段均已由上游补全文档，受影响的五个模块导入时的 `not documented` 错误为 0，补丁本身在每次启动时也已跳过安装。移除后不再执行 prestartup 的 `transformers` 导入与每次启动都要运行的 `subprocess.run` 探测。其余补丁保持不变（`apply_rotary_emb` 兼容、Z-Image `fuse_to_svdquant_linear` 懒加载 Linear、`ZImageModelPatcher` 的 `fast_disk` 兼容，以及 `prestartup_script.py` 中的源文件编码修复）。
  - 在 ComfyUI 0.50.0（Python 3.14.11、PyTorch 2.16.0+cu135、RTX 5060 Ti、nunchaku 1.3.1.post2、transformers 5.27.1）上经 ComfyUI-Manager `/manager/reboot` 重启实测：本节点包的 `Prestartup times` 为 **0.0 秒**（移除前 14:47 启动时为 17.5 秒），`ImageProcessorKwargs` 日志行 0 条、`Traceback` 0 条，`/object_info` 中本包全部 LoRA 加载器节点已注册，Z-Image-Turbo 工作流（`NunchakuZImageTurboLoraStackV4`，`retro_scifi-90s_anime_style_Z_image_turbo.safetensors`，强度 1.0）经 ComfyUI MCP `enqueue_workflow` 运行 `success`（48.96 秒，`Layers Applied: 150`）。
- **技术详情**：参阅 [v3.0.5 发布说明](v3.0.5.md)。

### v3.0.4
- **已移除**：QwenImage 手动 planar LoRA 注入（`patches/nunchaku_patch.py` 中的 `forward_with_manual_planar_injection` 及 `apply_nunchaku_patch()` 内的 `planar_ok` 代码块）。AWQ 调制层 LoRA（`img_mod`/`txt_mod`）改为通过 nunchaku 核心的 `AWQW4A16Linear.add_lora_delta` 钩子应用增量（`scale=1.0`，LoRA 强度已预先烘焙到 `final_B` 中），并在 `model._lora_slots` 中注册 `awq_mod_delta` 槽位；`reset_lora_v2` 对所有 `img_mod`/`txt_mod` 模块无条件调用 `clear_lora_deltas()`，不依赖 `_lora_slots`。调制分支中的 `_lora_original_forward` 恢复和 `_is_modulation_layer` 标记已删除。启动日志文案、组合报告标签、V1 的 `apply_awq_mod` 提示以及中英文 README 已同步更新。其余补丁保持不变（Z-Image `fuse_to_svdquant_linear` 懒加载 Linear、`ZImageModelPatcher` 的 `fast_disk` 兼容、`apply_rotary_emb` 兼容）。
- **已修复**：在本次迁移的实现与验证过程中同时发现的两处 bug（仅影响调制 `lora_deltas`，不影响非调制路径）：
  - 调制用 `final_A`/`final_B` 原先按 `module.qweight.device` 创建，在 CPU offload 下位于 CPU，导致核心 `AWQW4A16Linear.forward`（`x_flat @ a.t() @ b.t()`）报错 `RuntimeError: Expected all tensors to be on the same device, but got mat2 is on cpu, different from other tensors on cuda:0`。现改为在 `_get_compute_device()`（ComfyUI 的计算设备）上创建。
  - `lora_deltas` 是普通 Python 属性，核心的 `CPUOffloadManager.load_block`（`copy_params_into`，仅复制参数/缓冲区/`wtscale`）不会将其复制到 ping-pong 的 `buffer_blocks`，导致卸载到 CPU 的块收不到 `lora_deltas`，或重组后保留旧值。现改为在对应模型的 `offload_manager`（包括由 `set_offload` 重新创建的实例）上安装实例级 `load_block` 包装，在原加载完成后将 `transformer_blocks[block_idx]` 的 `lora_deltas` 复制到 `buffer_blocks[block_idx % 2]`。不修改全局类。
  - 在 ComfyUI 0.50.0（Python 3.14.11、PyTorch 2.16.0+cu135、RTX 5060 Ti、nunchaku 1.3.1.post2）实测：`add_lora_delta` 的输出与 `(x_flat @ a.t()) @ b.t() * scale` 转为输出 dtype 后逐位一致，`clear_lora_deltas()` 后精确恢复基础输出；Z-Image Turbo 回归运行成功（17.52 秒）。device 修复后，通过 ComfyUI MCP 实测 DiT `cpu_offload="enable"` 配合 `NunchakuQwenImageLoraStackV3` 成功（41.57 秒，`Modulation Patched: 120`），再切换到单 LoRA 加载器 `NunchakuQwenImageLoraLoader`（调制关闭）时也正确重置（`Modulation Patched: 0`）。
- **技术详情**：参阅 [v3.0.4 发布说明](v3.0.4.md)。

### v3.0.3
- **已移除**：Qwen VL CausalLM docstring 补丁（`patches/transformers_qwen_vl_docstring_patch.py`，248 行）及其 `prestartup_script.py` 接线（15 行：`_DOCSTRING_PATCH_PATH` 常量与加载并应用它的 `try` 块）。依据 v2.7.0 发布说明记录的基于版本的条件：受支持的最低 `transformers` 达到 5.23 或更高时移除该补丁；本节点包要求的非官方 nunchaku 1.3.1.post1/post2 声明 `transformers>=5.27.1`。在 transformers 5.27.1 上该补丁本就是空操作——其子进程 import 探测报告 clean，未安装任何 wrapper——移除后不再执行该探测：`CausalLM ModelOutput docstring patch skipped ...` 启动日志行消失，本节点包的 prestartup 时间从 14.5 秒降至 6.7 秒。
  - 在 ComfyUI 0.50.0（Python 3.14.11、PyTorch 2.16.0+cu135、RTX 5060 Ti、nunchaku 1.3.1.post2、transformers 5.27.1）上经 ComfyUI MCP 的 ComfyUI-Manager reboot 实测：`CausalLM` 日志行 0、`[ERROR]` 行 0、4 个 `NunchakuQwenImageLora*` 节点已注册、本节点包的 `Prestartup times` 为 6.7 秒（撤去前最后一次启动为 14.5 秒）。
- **技术详情**：参阅 [v3.0.3 发布说明](v3.0.3.md)。

### v3.0.2
- **已变更**：手动安装说明改为指向非官方 nunchaku **1.3.1.post2** 的 wheel。英文与中文 README 的「如何安装」wheel 表现在列出 [Hugging Face](https://huggingface.co/ussoewwin/Nunchaku-Unofficial) 上 Windows/Linux 与 Python 3.13/3.14 的 `nunchaku-1.3.1.post2+cu13.5torch2.16-...` wheel，替换了 1.3.1.post1 的 wheel 文件名。nunchaku 1.3.1.post2 是 1.3.1 系列针对上游 issue 复查的缺陷修复版：`kernels::cast` 越界（#963）、非连续张量互操作（#938）、`rotary_emb` 错误处理（#932）、`wtscale` 持久化（#862）与 `sm_90` INT4 门控（#950）。本版本没有节点代码改动。
- **技术详情**：参阅 [v3.0.2 发布说明](v3.0.2.md)。

### v3.0.1
- **已移除**：`copy_params_into` 补丁（`_safe_copy_params_into`、`apply_nunchaku_copy_params_patch`、`_copy_params_patched`）。nunchaku 1.3.1.post1 已在 core `nunchaku/utils.py:336-387` 实现强化版 `copy_params_into`：按名称匹配拷贝参数/缓冲区/子模块（带按位置回退），并在 `hasattr` 保护下重置 `wtscale`（`nvfp4` 为 `1.0`，其余为 `None`）。其余补丁不变（Z-Image `fuse_to_svdquant_linear` 懒加载 Linear 补丁、`ZImageModelPatcher` 的 `fast_disk` 兼容、QwenImage 手动 planar injection、`apply_rotary_emb` 兼容 shim）；启动日志不再输出 `Patched nunchaku.copy_params_into ...`。
  - 在 ComfyUI 0.50.0（Python 3.14.11、PyTorch 2.16.0+cu135、RTX 5060 Ti、DynamicVRAM/AIMDO 开启、nunchaku 1.3.1.post1）实测：启动日志显示其余补丁已应用、无 `copy_params_into` 补丁日志且无错误；Qwen Image CPU offload 运行（`NunchakuQwenImageDiTLoader`，`nunchaku_qwen_image_2512_best_quality_fp4.safetensors`，`cpu_offload="enable"` —— 每个采样步骤都会调用 core `copy_params_into` 的 CPUOffloadManager 路径）耗时 53.83 秒完成（1024x1024、10 步、cfg 2.5、euler/simple、seed 42），输出图像正常；Z-Image Turbo 回归运行（1024x1024、8 步、cfg 1.0、euler/simple、seed 42）耗时 15.29 秒完成，输出图像正常。
- **技术详情**：参阅 [v3.0.1 发布说明](v3.0.1.md)。

### v3.0.0
- **已变更**：**重大版本更新 —— 本节点包转向非官方 nunchaku 1.3.1+ 基线，并开始分阶段移除此前的 nunchaku 兼容补丁。** 上游 nunchaku 已不再更新，本项目现改用持续维护的分支（`ussoewwin/nunchaku-unofficial`）。**nunchaku 1.3.1+ 需要手动安装**：预编译 wheel（v1.3.1.post1，Python 3.13/3.14，PyTorch 2.16.0+cu135，CUDA 13.5）发布在 [Hugging Face](https://huggingface.co/ussoewwin/Nunchaku-Unofficial)。支持策略：仅 Python 3.13+、仅最新版 PyTorch、ComfyUI-nunchaku 1.2.0+。
  - 英文与中文 README 新增「如何安装」一节：手动安装 nunchaku 1.3.1 的 wheel 表与安装命令、ComfyUI-nunchaku 以及本节点包。
  - 移除方针与 README 公告一致：修复应属于 Nunchaku 库本身，补丁分阶段移除。
- **已移除**：`SVDQW4A4Linear.from_linear` 补丁（`_patched_svdqw4a4_from_linear`、`apply_svdqw4a4_lazy_linear_patch`、`_svdq_from_linear_patched`）。nunchaku 1.3.1.post1 已在 core `nunchaku/models/linear.py` 中实现同一修复：`from_linear` 先判断 `"torch_dtype" in kwargs`（旧写法 `kwargs.pop("torch_dtype", linear.weight.dtype)` 即使传入了 `torch_dtype` 也会求值 `linear.weight.dtype`），当 `linear.weight is None` 时回退到 `torch.bfloat16`，device 也从 kwargs、weight 或 CUDA 解析。此前本节点的补丁覆盖了该 core 实现，且在 `weight is None` 且未传 `torch_dtype` 时抛出 `TypeError`；现在直接走 core 实现。启动日志相应改为（`Z-Image lazy Linear compat ...`）。
  - 其余补丁暂未改动：Z-Image `fuse_to_svdquant_linear` 懒加载 Linear 补丁、`ZImageModelPatcher` 的 `fast_disk` 兼容、`copy_params_into` 安全 CPU offload 补丁、QwenImage 手动 planar injection，以及 `apply_rotary_emb` 兼容 shim。
- **已新增**：`md/NUNCHAKU_PATCH_REMOVAL_PLAN.md` —— 对每个 monkey patch 的完整清单与移除/保留判定及基于 nunchaku 1.3.1.post1 的实测依据；移除 planar 补丁前把 QwenImage modulation LoRA 迁移到 `AWQW4A16Linear.add_lora_delta` / `clear_lora_deltas` 的计划；以及验证计划。
- **已验证**：在 ComfyUI 0.50.0（Python 3.14.11、PyTorch 2.16.0+cu135、RTX 5060 Ti、DynamicVRAM/AIMDO 开启、nunchaku 1.3.1.post1）实测：启动日志显示新文案且不再出现 `Patched SVDQW4A4Linear.from_linear`，其余补丁（Z-Image fuse lazy-Linear、`fast_disk`、`copy_params_into`、planar、rotary）均已应用；Z-Image DiT 模型加载（`NunchakuZImageDiTLoader`，`svdq-fp4_r128-z-image-turbo.safetensors`）耗时 10.04 秒完成（`unet_dtype: torch.bfloat16, manual_cast_dtype: None, svdq_linear_dtype: torch.bfloat16`）；完整的 1024x1024、8 步 Z-Image-Turbo 文生图（euler/simple、cfg 1.0、seed 42）耗时 19.68 秒完成，生成图像经目视确认正常。
- **技术详情**：参阅 [v3.0.0 发布说明](v3.0.0.md)。

### v2.7.3
- **修复**：**由其他包注册到 `sys.modules` 的占位模块，不再中断本节点整套 nunchaku 补丁的应用** —— 补丁扫描会遍历 `sys.modules` 的每一项并用 `hasattr` / `getattr` 探测。若某个包注册了「访问属性即抛异常」的占位模块（例如 `xformers._C_flashattention`，其 `__getattr__` 抛出 `ImportError("_C_flashattention unavailable")`），该探测会把 `ImportError` 透传出来（`hasattr` 只吞 `AttributeError`），`apply_nunchaku_patch()` 在前两个补丁之后即以 `Error importing/applying Nunchaku monkey patch: _C_flashattention unavailable` 停止。
  - 中断期间失效的部分（以同型占位模块实测）：`fuse_to_svdquant_linear` 的懒加载 Linear 契约、`copy_params_into` 的安全 CPU offload 拷贝、`ZImageModelPatcher` 的 `fast_disk` 兼容、以及 Qwen LoRA 的 planar injection，全部未应用。
  - 修复方式：`_module_name()` 通过 `object.__getattribute__` 读取 `__name__`，不会触发模块级 `__getattr__`；`_is_stub_module()` 跳过 `xformers` / `flash_attn` 命名空间（二者从不是补丁对象）；`_safe_target_getattr()` 把 `AttributeError`、`ImportError`、`TypeError` 一律视为「不存在」而不是向外抛出。fuse-Linear 扫描与 `ZImageModelPatcher` 扫描都改用它们。
  - 修改后实测（先注册同型占位模块）：`apply_nunchaku_patch()` 返回 `True`，`fuse_to_svdquant_linear`、`copy_params_into`、`fast_disk` 兼容、Qwen planar injection 全部安装成功。
  - 影响范围：仅 `patches/nunchaku_patch.py`。注册占位模块的那个包未被改动，nunchaku 包及其内核亦未修改。
- **技术详情**：参阅 [v2.7.3 发布说明](v2.7.3.md)。

### v2.7.2
- **修复**：**出荷源文件全部改为 ASCII，并在前置启动阶段救回被以旧代码页重新保存的源文件** —— 若 `.py` 被编辑器或安装流程以 ANSI / cp936 / cp932 / cp1252 重新保存，它就不再是有效的 UTF-8，导入时报 `(unicode error) 'utf-8' codec can't decode byte 0xNN`，该文件所属的包随之加载失败。本节点现在把这个情况一并接下来，不限于本包。（[Issue #35](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/35)）
  - 出荷源文件仅含 ASCII：31 个出荷 `.py` / `.js` 中有 20 个带 239 个非 ASCII 字符（日志里的表情、制表符、箭头、控件名前缀）。全部替换为 ASCII（`[i]`、`[OK]`、`[X]`、`[warn]`、`[box]`、`[reload]`、`[tool]`、`-`、`->`、`<-`、`+`/`-`/`|`、`delta`、`OK`）；V1 堆节点的强度箭头改为用 canvas 画三角形，不再使用 `U+25B6` / `U+25C0` 字形；控件名不再带表情前缀。改动后实测：31 个出荷文件非 ASCII 为 0，23 个 `.py` 的 `compile` 全部通过，8 个 `.js` 的 `node --check` 全部通过。
  - 为何 ASCII 才是根治：ASCII 字节在任何代码页转换下都不变，文件以 ANSI 重新保存后仍逐字节相同，用户的编辑器再也无法破坏本包。
  - 前置启动阶段的源文件救回：`prestartup_script.py` 包裹 `SourceFileLoader.get_code` 与定义 `source_to_code` 的那个类，仅在原解码失败时介入。它依次尝试本地代码页、`cp936`、`cp932`、`cp1252`、`big5`、`shift_jis`、`latin-1`，并输出文件名、首个非法字节位置与实际采用的代码页 —— 不做任何隐藏。实测：cp936 保存的模块、包内子模块、以及覆写 `get_code` 的加载器（与 ComfyUI governance 加载器同型）均可加载；真正的 `SyntaxError` 仍照原样抛出；重复安装不会重复包裹。
  - 正常路径无额外成本：仍先走原加载器，逐字节不变，`.pyc` 缓存照旧。设置 `HSWQ_NO_ENCODING_RESCUE=1` 可关闭，关闭本身也会输出日志。
  - 需明示的限制：救回的文件保留其字节；保存时代码页无法表示的字符当时已被替换，因此救回的文本可能与作者原文不同。日志会说明这一点。
- **技术详情**：参阅 [v2.7.2 发布说明](v2.7.2.md)。

### v2.7.1
- **修复**：`prestartup_script.py` 不再导入 `torch` —— 移除 `patches/nunchaku_patch.py` 中模块级的 `import torch`，`apply_qwen_image_apply_rotary_emb_compat()` 改用导入钩子而非导入 `comfy.ldm`。因此 ComfyUI 不再因本节点打印 `WARNING: Potential Error in code: Torch already imported`（实测：prestartup 结束后 `torch=False comfy=False`；[Issue #53](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/53)、[Issue #51](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/51)）。
  - 钩子在 `comfy.ldm.qwen_image.model` 被导入的瞬间注入别名；若该模块已在 `sys.modules` 中则立即注入。三道跳过判定（已注入 / ComfyUI 原生导出该符号 / ComfyUI-nunchaku 不再导入）保持不变。
  - 在 ComfyUI 0.46.0 上仍是第二道判定生效：`apply_rotary_emb compat skipped: ComfyUI already exports apply_rotary_emb`，不安装别名。
- **移除**：用于隐藏该警告的 `logging` 过滤器（`_TorchPreimportWarningFilter`、`suppress_torch_preimport_warning`、`QWENIMAGE_SUPPRESS_TORCH_WARNING`）。消息不再被任何地方抑制 —— 它消失是因为导入本身不再发生。
- **技术详情**：参阅 [v2.7.1 发布说明](v2.7.1.md)。

### v2.7.0
- **新增**：为尚未更新 transformers 的用户恢复 `patches/transformers_qwen_vl_docstring_patch.py` 及其在 `prestartup_script.py` 中的接线 —— 低于 5.23 的版本在导入 `qwen3_vl` / `qwen2_5_vl` 时仍会打印 `[ERROR] ... loss/logits ... but not documented`，这些用户需要该防护。
  - v2.6.9 删除该补丁的依据是 transformers 5.23.0 不再通过 `ModelOutputArgs` 合并父类文档。该结论只对 5.23.0 及之后成立；更早版本仍会合并，因此那两行 `[ERROR]` 仍会出现。
  - 新栈上的行为不变：两道门都恢复，导入探测在子进程中执行，导入干净时不安装任何包装（transformers 5.23.0：stdout 与 stderr 的 `[ERROR]` 均为 0 行）。
  - 新栈上的成本：每次启动一次子进程导入（开发机实测 29.82 秒），最终落在跳过分支。
- **技术详情**：参阅 [v2.7.0 发布说明](v2.7.0.md)。

### v2.6.9
- **已移除**：`patches/transformers_qwen_vl_docstring_patch.py` 及其在 `prestartup_script.py` 中的接线 —— transformers 5.23.0 上不再出现 Qwen3-VL / Qwen2.5-VL 的 `[ERROR] ... loss/logits ... but not documented` 导入噪声，该预防性包装已成为冗余。
  - 不再需要的原因：transformers 5.23.0 不再为这两个 modeling 把 `CausalLMOutputWithPast` 的文档合并进模型专属的 `ModelOutputArgs` 子类 —— `qwen3_vl` / `qwen2_5_vl` 直接返回 `CausalLMOutputWithPast`，唯一的自定义输出类为 `BaseModelOutputWithDeepstackFeatures`，因此打印该行的校验不再触发。
  - 实测（无该补丁）：导入 `transformers.models.qwen3_vl.modeling_qwen3_vl` 与 `transformers.models.qwen2_5_vl.modeling_qwen2_5_vl`，stdout 的 `[ERROR]` 为 0 行、stderr 为 0 行。
  - 范围：仅移除 Qwen VL 这一支；`patches/transformers_image_processor_kwargs_patch.py`（deepseek_vl_hybrid / kimi_k25 / paddleocr_vl）未动。
- **技术详情**：参阅 [v2.6.9 发布说明](v2.6.9.md)。

### v2.6.8
- **已修复**：ComfyUI v0.44.0 下，Qwen Image ControlNet 经 `ComfyQwenImageWrapper` 重复执行时抛出 `RuntimeError: Expected all tensors to be on the same device, but got mat1 is on cuda:0, different from other tensors on cpu`。
  - 根因：ComfyUI v0.44.0 在模块加入核心的权重供给契约之前，会让权重保持文件形态留在 CPU 侧。Qwen Image ControlNet 直接调用 `base_model.img_in()`，绕过了 wrapper 的 forward，因此这些模块从未加入契约，线性层拿到 CUDA 输入却配着 CPU 权重（`comfy/ldm/qwen_image/controlnet.py:151`）。
  - 修复：`ComfyQwenImageWrapper.__init__` 现在把 ControlNet 借用的 5 个模块属性（`img_in`、`txt_in`、`txt_norm`、`time_text_embed`、`pe_embedder`）及其子模块纳入 cast 契约。该集合之外的模块不动，已加入契约的模块保持原样。
  - 实测：关闭契约时同一 `RuntimeError` 复现；开启后该层返回 CUDA 结果（对单位权重 `maxdiff` 为 0.0），5 个属性之外的模块 `comfy_cast_weights` 仍为 `False`。
- **技术详情**：参阅 [v2.6.8 发布说明](v2.6.8.md)。

### v2.6.7
- **已修复**：ComfyUI >= 0.38 下对 Nunchaku Z-Image 模型执行任何 `model.clone()` 时抛出 `TypeError: ZImageModelPatcher.__init__() got an unexpected keyword argument 'fast_disk'`（例如采样过程中 EasyCache 节点会调用 `model.clone()`；升级 ComfyUI v0.38.1 后出现）。
  - 根因：ComfyUI v0.38 的 `ModelPatcher.clone()` 重新实例化子类时必定传入 `fast_disk=`，而上游 ComfyUI-nunchaku（已停止开发）的 `ZImageModelPatcher.__init__` 只声明 `(model, load_device, offload_device, size, weight_inplace_update)`。clone 失败还会在 GC 时对半成品对象连带抛出 `AttributeError: 'ZImageModelPatcher' object has no attribute 'pinned'`。
  - 修复：`patches/nunchaku_patch.py` 新增 `apply_nunchaku_zimage_fast_disk_patch()` —— 内存运行时包装，让 `ZImageModelPatcher.__init__` 接受并保存 `fast_disk`，nunchaku 包文件本身 100% 不动。幂等（带标记的包装器）；若未来 nunchaku 版本已声明该参数则自动 no-op；仅通过 `sys.modules` 扫描定位类（绝不重新 import，保证打补丁的就是 ComfyUI 实际在用的类对象）；加载顺序竞态与 fuse 补丁共用已有的重试定时器。
  - 实测：独立构造测试通过（fast_disk 正确保存，`svdq_backup`/`pinned` 完好，旧式调用不受影响）；完整混合工作流（HSWQ ConvRot NVFP4 UNet + INT8 ControlNet patches + EasyCache clone）端到端无错误跑通。
- **技术详情**：参阅 [v2.6.7 发布说明](v2.6.7.md)。

### v2.6.6
- **已移除**：`patches/rgthree_logo_route_guard.py` —— 由于 [rgthree-comfy#763](https://github.com/rgthree/rgthree-comfy/pull/763)（由 ussoewwin 提交）已在上游合并，rgthree logo 路由的自防御补丁不再需要；同时删除了 `__init__.py` 中对应的 import 与调用块。
  - 该补丁原本只校验 rgthree 为其 logo 抓取的内容，并在非 SVG 时回退到随包 SVG；上游修正到位后（本机安装的 rgthree-comfy 中已包含提交 `17f1848`），它已成为冗余。
  - 其他内容未做任何改动：其他补丁、模块与节点行为均不受影响（已实测——代码库中无残留引用，语法检查通过）。
- **技术详情**：参阅 [v2.6.6 发布说明](v2.6.6.md)。

### v2.6.5
- **已修复**：ComfyUI 前端开始把自定义部件“采用”为具象类之后，V1 LoRA 堆叠节点（`NunchakuQwenImageLoraStackV1`、`NunchakuZImageTurboLoraStackV1`）丢失了行交互：右键行命中检测、自定义四项菜单（开关 / 上移 / 下移 / 移除）、行的上下移动、以及载入工作流时的行清理全部失效。
  - 根因：部件采用会保留同一个部件对象但替换其 prototype（`adoptConcreteWidget`），因此 `w instanceof NunchakuLoraWidget` 恒为 `false`，`js/z_qwen_lora_dynamic_v1.js` 与 `js/zimageturbo_lora_dynamic_v1.js` 中的 4 处判定不再命中。
  - 修复（[PR #54](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/pull/54)，由 DrJKL 贡献）：改用各节点已有的实时 `loraWidgets` 成员关系作为身份契约，替代 `instanceof`，每文件 4 行，不添加持久化标记、不新增状态。在没有部件采用机制的前端上行为不变。
  - 影响范围：部件采用机制自 ComfyUI_frontend v1.53.3 起存在（上游追踪 issue [Comfy-Org/ComfyUI_frontend#17817](https://github.com/Comfy-Org/ComfyUI_frontend/issues/17817)）。V2/V3/V4 与 `widgethider.js` 已实测不受影响。
- **技术详情**：参阅 [v2.6.5 发布说明](v2.6.5.md)。

### v2.6.4
- **新增**：rgthree-comfy logo 路由自防御补丁 —— `patches/rgthree_logo_route_guard.py` 会校验 rgthree 从 `tool.comfy.Icon` 缓存的返回内容，非 SVG（代理 / 强制门户 / CDN 错误页）时回退到 rgthree 自带的 logo。
  - 未做校验时，`rgthree-comfy/py/server/routes_config.py:get_logo` 中的 `str.format()` 会对每个请求抛出 `ValueError: unexpected '{' in field name`（错误内容被缓存，直到重启），而仅让异常消失会把错误页当作 logo 渲染。
  - 在 `routes_config` 已导入时立即应用，并在 `PromptServer` 启动时再次应用（UI 会在任何提示运行前请求 logo）。正常 SVG 内容原样透传。
- **移除**：`patches/sam3_seg_features_scalp_patch.py` —— 上游 Comfy-Org/ComfyUI PR #15979 已合并且 ComfyUI v0.35.0+ 已内置，该兼容补丁成为无效代码（仅删除该补丁，其他补丁未动）。
- **文档**：新增技术指南 `md/RGTHREE_LOGO_GUARD_AND_SAM3_PATCH_REMOVAL.md`。
- **技术细节**：参见 [v2.6.4 发布说明](v2.6.4.md)。

### v2.6.3
- **新增**: 针对 SAM3（Segment Anything 3）非 multiplex 检查点的上游兼容补丁 — `patches/sam3_seg_features_scalp_patch.py` 修复使用文本提示运行时**掩码为空 / 接近全黑**的问题。
  - 根本原因: ComfyUI 的 `SAM3Detector._detect` 将全部 4 个 FPN 层级传给 `SegmentationHead`，而 `scalp=1` 仅保留 3 个给编码器；head 随后用空间错误的 `encoder_visual` 裁剪替换最小的 36px 层级，导致所有掩码 logit 偏向负值。
  - 修复: 补丁预裁剪输入并临时将 `self.scalp` 设为 0 再调用原始 `_detect`，使分割头与编码器接收相同层级。
  - **上游合并后自动失效**（Comfy-Org/ComfyUI PR #15979），对 multiplex 模型（SAM3.1，scalp=0）为**无操作**。
- **技术详情**: 参见 [v2.6.3 发布说明](v2.6.3.md)

### v2.6.2
- **已修复**: Nunchaku CPU Offload 参数复制（`copy_params_into`）期间的 `AssertionError: assert not hasattr(md, "wtscale")` 及 `AttributeError: 'SVDQW4A4Linear' object has no attribute 'wtscale'` 报错。
  - Nunchaku 的 `CPUOffloadManager` 通过深拷贝 Block 0 创建两个 GPU ping-pong 缓冲区（`buffer_blocks`）并交替使用。
  - 当传输源模块不包含量化 `wtscale` 属性的后续块（例如非量化层、注入 LoRA 的模块或 USDU 分块采样）时，由于循环使用的 GPU 缓冲区残留了先前迭代的 `wtscale` 属性，导致上游 `assert not hasattr(md, "wtscale")` 断言失败崩溃。
  - `patches/nunchaku_patch.py` 现提供内存运行时动态补丁（`apply_nunchaku_copy_params_patch`），替换 `nunchaku.utils` 与 `nunchaku.models.utils` 中的 `copy_params_into`。
  - 补丁采用**键名精确匹配的参数/缓冲区复制**（`named_parameters`、`named_buffers`、`named_modules`）以消除 LoRA 层带来的位置错位，存在时安全同步 `wtscale`，不存在时赋予合法的默认值（`nvfp4` 为 `1.0`，`int4` 为 `None`）而非执行属性删除（`delattr`），保持 `site-packages` 100% 纯净未修改。
- **文档**: 新增英文技术文档 `md/NUNCHAKU_OFFLOAD_WTSCALE_ASSERTION_FIX.md`。
- **技术详情**: 参见 [v2.6.2 发行说明](v2.6.2.md) 获取完整说明

### v2.6.1
- **已记录**: LoRA 型 ControlNet 无法用于 Nunchaku Qwen Image（例如 `qwen_image_union_diffsynth_lora.safetensors`）。调查结果：
  - 该 LoRA（Comfy-Org 的 Qwen-Image-DiffSynth-ControlNets，原为 DiffSynth-Studio 的 Qwen-Image-In-Context-Control-Union）是对全部 60 个 transformer 块的 rank 64 全量 LoRA，**没有任何控制注入机制**；条件必须作为参考潜在（ref）token 从外部注入。
  - **ref-concat**（`index` / `index_timestep_zero`）在 Nunchaku Qwen Image 上会产生**双重结构伪影**（参考图像被绘制为内部小图）。
  - **隔离 kv_cache 注入**（Krea2 openpose 方式）对该 LoRA **完全无法引导生成**。
  - 双重结构伪影**并非 Nunchaku 特有**：即使在标准 bf16 Qwen Image 模型上，该 LoRA 也会绘制内部小图（bf16 还会额外绘制外部画面，而 Nunchaku 不会）。
- **推荐**: 对于 Nunchaku Qwen Image，请使用**标准（非 model-patch）ControlNet**，例如阿里巴巴的 [Qwen-Image-2512-Fun-Controlnet-Union](https://huggingface.co/alibaba-pai/Qwen-Image-2512-Fun-Controlnet-Union)，通过 ComfyUI 常规的 Apply ControlNet 流程使用。
- **文档**: 更新 README 的 "Known Limitations"，补充了 Nunchaku Qwen Image 上 **model-patch 型** 与 **LoRA 型** ControlNet 的详细技术背景。
- **技术详情**: 参见 [v2.6.1 发行说明](v2.6.1.md) 获取完整说明

### v2.6.0
- **已更改**: ControlNet 节点名称由 `NunchakuQI&ZITDiffsynthControlnet` 改为 **`Nunchaku ZI Diffsynth Controlnet&Krea2 LoRA ControlNet`**（内部类名不变：`NunchakuQwenImageDiffsynthControlnet`，已有工作流无需修改即可加载）。
- **明确支持范围**:
  - **Z-Image-Turbo（ZI 路由）**：支持 **Nunchaku**（量化）以及所有非量化 / 量化 Z-Image 模型。
  - **Qwen Image（QI 路由）**：支持所有**非 Nunchaku** 的 Qwen Image 模型（非量化与量化均支持，如 HSWQ ConvRot INT8）。**Nunchaku Qwen Image 不受支持**（量化后的 hidden-state 尺度不匹配会导致输出损坏）。QI 路由请使用标准 bf16 Qwen Image 模型，ZI 路由请使用 Nunchaku Z-Image-Turbo。
- **已修复**: 路由分类现在能识别标准（非 Nunchaku）`QwenImageTransformer2DModel` 并路由到 `qwenimage_standard` 路径，DiffSynth ControlNet 可在标准 bf16 Qwen Image 模型上正常工作。
- **文档**: 更新 README（EN + ZH）— 节点图片、精确的支持范围说明与用法说明。
- **技术详情**: 参见 [v2.6.0 发行说明](v2.6.0.md) 获取完整说明

### v2.5.9
- **已修复**: ComfyUI 启动时来自 Hugging Face `transformers` `@auto_docstring` 的 `[ERROR]` 日志噪音 —— `DeepseekVLHybridImageProcessorKwargs`（`high_res_size`）、`Kimi_K25ImageProcessorKwargs`（`merge_size`）、`PaddleOCRVLImageProcessorKwargs`（`min_pixels` / `max_pixels`）共 13 行 "but not documented" 报错。上游 TypedDict docstring 无法通过校验：`high_res_size` 行多了一个前导空格导致解析器匹配不到；kimi 的 docstring 写的是 `merge_kernel_size` 而注解为 `merge_size`；paddleocr 完全未记录 `min_pixels` / `max_pixels`。
- **非侵入式修复**: 不修改 `site-packages`。`prestartup_script.py` 在进程内包装 `get_args_doc_from_source`（与 v2.4.7 CausalLM docstring 补丁同一设计），使这四个字段通过回退源字典被解析。
- **上游自动禁用（全自动）**: 每次 ComfyUI 启动都会探测上游；一旦 `transformers` 修复了 docstring，补丁会自动跳过自身。无需环境变量或用户开关。
- **文档**: 新增英文技术说明 `md/TRANSFORMERS_IMAGE_PROCESSOR_KWARGS_DOCSTRING_PATCH.md`。
- **技术详情**: 参见 [v2.5.9 发行说明](v2.5.9.md) 获取完整说明

### v2.5.8
- **已修复**: 当预编译 LoRA 缓存文件在磁盘上损坏（头部可读、数据区不可读）时，ComfyUI 不再因 Windows 致命 "page error" 崩溃。`load_precompiled()` 现在改为以普通字节方式读取缓存，而非使用基于 mmap 的 `load_file`，因此同一损坏会以普通 Python `OSError` 形式暴露，加载器会自动回退到完整的重新融合。
- **技术详情**: 参见 [v2.5.8 发行说明](v2.5.8.md) 获取完整说明

### v2.5.7
- **已移除**: 从注册节点映射及文档中移除了旧版节点 `NunchakuQwenImageLoraStack`（"Nunchaku Qwen Image LoRA Stack (Legacy)"）。请使用 `NunchakuQwenImageLoraStackV1`、`V2` 或 `V3` 替代。
- **技术详情**: 请参阅 [v2.5.7 发行说明](v2.5.7.md) 获取完整说明

### v2.5.6
- **已添加**: AMD/ROCm 兼容性 — nunchaku 仅支持 NVIDIA CUDA，在 AMD/ROCm 系统上不可用。本包现在会在启动时探测 nunchaku 可用性（`_NUNCHAKU_AVAILABLE`），并在这类系统上自动禁用所有依赖 nunchaku 的节点（`NunchakuQwenImageLoraLoader/Stack`、`V1`/`V2`/`V3`、`NunchakuZImageTurboLoraStackV1`/`V4`）；它们将不再注册。
- **AMD/ROCm 上仍可使用**: 不依赖 nunchaku 的 Krea2 ControlNet 节点保持完整功能 — `Krea2ControlNetLoraLoader` 以及 `NunchakuQI&ZITDiffsynthControlnet` 的 Krea2 路由。
- **清晰的错误**: 运行时 nunchaku 导入已加防护，旧工作流会收到清晰的 `RuntimeError`（"nunchaku is required..."），而非曲折的 `ImportError`。缺少依赖时，启动时会输出 `[ROCm/AMD] nunchaku is not available...` 警告日志。
- **文档**: README（EN + ZH）已更新，新增 AMD / ROCm 兼容性章节。
- **技术详情**: 参见 [v2.5.6 发行说明](v2.5.6.md) 获取完整说明

### v2.5.5
- **已添加**: 在 `NunchakuQI&ZITDiffsynthControlnet` 中新增 Krea2 **openpose** ControlNet LoRA 支持（`krea2_turbo_openpose_controlnet.safetensors`）。
- **互斥路由**: Krea2 路由现在会根据 LoRA 文件自动检测控制子类型 —— **depth**（`first.weight` 扩展投影）与 **openpose**（纯块 LoRA）。openpose 分支与既有的 depth / Qwen Image / Z-Image / Nunchaku 路由完全隔离；现有行为不受任何影响。
- **原生参考潜变量条件**: 姿态图经 VAE 编码后，以原生 Krea2 参考潜变量（`index_timestep_zero`）注入 —— 这正是该 openpose 控制 LoRA 训练时所采用的条件通路（256 个块补丁，rank 32，作用于全部 28 个 DiT 块及 txtfusion 的 layerwise/refiner 块）。
- **新增 `use_kv_cache` 选项**（默认 `True`）: 隔离参考 K/V 模式 —— 在 t=0 时执行一次参考前向，预先计算每个块的 K/V，并在每个采样步作为额外 attention key 注入。与参考工作流使用的 ai-toolkit kv_cache 训练约定一致。设为 `False` 可回退到原生 joint 模式参考。
- **文档**: 英文 README 与中文 README 已更新，新增独立的 Krea2 Depth 控制 与 Krea2 OpenPose 控制 章节。
- **技术详情**: 参见 [v2.5.5 发行说明](v2.5.5.md) 获取完整说明

### v2.5.3
- **已变更**: 部分采用 PR #52 合并方案。
- **技术详情**: 请参阅 [v2.5.3 发行说明](v2.5.3.md) 获取完整说明

### v2.5.2
- **已修复**: 抑制了 ComfyUI 启动时的无害警告 `WARNING: Potential Error in code: Torch already imported, torch should never be imported before this point.`（[Issue #53](https://github.com/ussoewwin/ComfyUI-QwenImageLoraLoader/issues/53)）。该警告出现，是因为必需的 `apply_rotary_emb` prestartup 垫片必须导入在模块层级导入 `torch` 的 `comfy.ldm` 模块（此时所有 CUDA 环境设置均已完成，因此无害）。在 `prestartup_script.py` 早期安装的一次性根日志过滤器仅丢弃这一条消息，其余所有日志照常输出。可通过 `QWENIMAGE_SUPPRESS_TORCH_WARNING=0` 关闭该抑制。
- **技术详情**: 请参阅 [v2.5.2 发行说明](v2.5.2.md) 获取完整说明

### v2.5.1
- **已添加**: 通过 `Krea2ControlNetLoraLoader` 以及 `NunchakuQI&ZITDiffsynthControlnet` 中的 Krea2 路由，新增 Krea2 depth ControlNet LoRA 支持。从 `controlnet` 文件夹加载 Krea2 depth controlnet-lora 文件（例如 `krea2-depth-control-lora.safetensors`），将其 `MODEL_PATCH` 输出连接到 controlnet 节点的 `model_patch` 输入，并在 Krea2 / SingleStreamDiT 模型上应用 depth 条件。
- **技术详情**: 请参阅 [v2.5.1 发行说明](v2.5.1.md) 获取完整说明

### v2.5.0
- **已添加**: 恢复了以前未注册的 NunchakuQI&ZITDiffsynthControlnet 节点。
- **已修复**: 修复了由于自定义前向循环跳过动态调整大小而导致 ControlNet 无法应用于 Nunchaku Qwen Image 模型的问题。
- **技术详情**: 请参阅 [v2.5.0 发行说明](v2.5.0.md) 获取完整说明

### v2.4.7
- **已修复**: ComfyUI 启动时，导入 Qwen3 VL / Qwen2.5 VL *CausalLMOutputWithPast 会触发 Hugging Face transformers 的 @auto_docstring，在控制台输出 [ERROR] loss / [ERROR] logits。这不是本节点 LoRA 加载逻辑的缺陷。由于上游何时修复尚不确定，本节点仅在 prestartup_script.py 内包装 get_args_doc_from_source 来吸收该问题（不修改 site-packages，不过滤 stderr）。
- **上游自动禁用（全自动）**: 每次 ComfyUI 启动时，补丁会探测上游 ModelOutputArgs 并运行子进程 Qwen VL 导入测试。一旦上游 transformers 修复，下次启动时将自动跳过补丁。无需环境变量或用户开关（与仍允许通过 QWENIMAGE_ROTARY_COMPAT 退出的 v2.4.6 apply_rotary_emb 兼容垫片不同）。
- **说明**: LoRA 行为未变。根因是导入这些 ModelOutput 类时（常由其他自定义节点或工作流触发）上游 transformers 对 Qwen VL @auto_docstring 的校验。
- **技术详情**: 请参阅 [v2.4.7 发行说明](v2.4.7.md) 获取完整说明

### v2.4.6
- **已修复**: ComfyUI 0.24.x 启动时 ComfyUI-nunchaku 导入 Qwen Image 节点失败的问题（ImportError: cannot import name 'apply_rotary_emb' from 'comfy.ldm.qwen_image.model'）。通过本自定义节点的早期 prestartup_script.py 垫片，将 apply_rotary_emb 别名为 ComfyUI 的 apply_rope1（无需修改 ComfyUI-nunchaku 文件）。
- **技术详情**: 请参阅 [v2.4.6 发行说明](v2.4.6.md) 获取完整说明

### v2.4.5
- **已添加**: 在 zhmd/ 目录下新增中文文档页面（README 与发行说明），并在英文与中文 README 及发行说明页面提供双语语言切换。
- **技术详情**: 请参阅 [v2.4.5 发行说明](v2.4.5.md) 获取完整说明

### v2.4.4
- **已修复**: 在 compose_loras_v2 中恢复 v2.2.7 的首个 LoRA 重复文件读取消除功能（v2.3.0 AWQ 重构中的回归）。首个 LoRA 只加载一次并在主循环中重用，为 Qwen Image 和 Z-Image-Turbo 加载器减少了 50% 的重复文件 I/O、反序列化和密钥分类。与 AWQ 调制层猴子补丁完全兼容。
- **技术详情**: 请参阅 [v2.4.4 发行说明](v2.4.4.md) 获取完整说明

### v2.4.3
- **已修复**: 修复了 Z-Image / SVDQ 与 ComfyUI 延迟（惰性）Linear 权重的崩溃问题（AttributeError: 'NoneType' object has no attribute 'dtype'），通过修补 SVDQW4A4Linear.from_linear 和 fuse_to_svdquant_linear，包括加载顺序差异的启动重试。
- **技术详情**: 请参阅 [v2.4.3 发行说明](v2.4.3.md) 获取完整说明

### v2.4.2
- **已修复**: 修复了 Nunchaku Qwen Image 模型的 Qwen Image ControlNet（例如 Fun ControlNet）问题 — ComfyQwenImageWrapper 现在暴露 process_img 并将 ControlNet 所需的属性（patch_size, pe_embedder, img_in, txt_norm, txt_in, time_text_embed）转发到内部模型，以便当基础模型是包装器时 Union ControlNet 可以工作。
- **已修复**: 修复了访问 model_wrapper.model 时的 RecursionError（例如在 NunchakuQwenImageLoraStackV3 中）— __getattr__ 现在通过 _modules 而不是 self.model 获取内部模型，以避免无限递归。
- **技术详情**: 请参阅 [v2.4.2 发行说明](v2.4.2.md) 获取完整说明

### v2.4.1
- **已添加**: Nunchaku Z-Image-Turbo LoRA Stack V1，rgthree 风格 UI - 与 Qwen Image LoRA Stack V1 相同的布局：每行包含切换、LoRA 名称和强度。仅用于官方 Nunchaku Z-Image 加载器。使用 compose_loras_v2。无法与 ComfyUI Nodes 2.0 正常工作；与 Nodes 2.0 一起使用时，按 F5 刷新将反映更改。
- **相关问题**: 问题 #12 - 请求更好的 LoRA 选项 (rgthree 风格 UI), 问题 #36 - 请求启用/禁用 LoRA 功能

### v2.4.0
- **已添加**: Nunchaku Qwen Image LoRA Stack V1，rgthree 风格 UI - 受 Power Lora Loader (rgthree-comfy) 启发的简洁、极简界面。每行包含切换、LoRA 名称和强度。
- **已合并**: PR #49 - feat(qwen_lora): 添加 Nunchaku Qwen Image LoRA Stack V4，rgthree 风格 UI (由 avan06 提出)
- **注意**: 无法与 ComfyUI Nodes 2.0 正常工作。请使用标准 (LiteGraph) 画布。
- **相关问题**: 问题 #12 - 请求更好的 LoRA 选项 (rgthree 风格 UI), 问题 #36 - 请求启用/禁用 LoRA 功能
- **技术详情**: 请参阅 [v2.4.0 发行说明](v2.4.0.md) 获取完整说明
