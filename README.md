# Qwen3.8-Flash-Next-ZH-Writing-RP

> [V2 中文均衡轨（32G/48G/64G 推荐）](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-ZH-Writing-RP-V2) | [V2 英文轨 (EN)](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-EN-Writing-RP-V2) | [HF 系列合集](https://huggingface.co/collections/FangZhangTNS/qwen38-flash-next-reap-pruned-writing-and-rp-6b10982e97635bffcb628d09) | [English Technical Overview (README_EN.md)](README_EN.md) | [盲评报告 (ZH)](docs/BENCHMARK_REPORT_ZH.md)

面向 **Qwen3.8-Flash-Next**（48 层，每层 512 路由专家 -> 剪枝至 192 或 128 专家，top-10 不变；底座为 `Qwen/Qwen3.8-Flash-Next` 叠加 `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2` 96 个非专家张量补丁）的零训练 MoE 专家剪枝与量化工具链。

**V1 版本（`ZH-Writing-RP`）**是专为**中文文学写作与中文角色扮演（酒馆 RP）**打造的垂直领域剪枝版，目标是让普通 **24G–32G 内存 + 8G–16G 显存** 的家用机和游戏本无需加内存、无需换显卡，即可在 262K 超长上下文中本地离线流畅运行 3-bit / 4-bit 高精度大模型（零 API 费用）；同时提供面向多卡 `vllm==0.34.0` 服务器的 4 档校准量化 Safetensors 与零补丁独立 512 专家 MTP 包。

---

## 给小白的一键部署提示词（不会敲命令直接抄）

如果你不熟悉命令行、不会配 Strata 参数，直接把下面这段提示词复制发给你常用的本地智能体工具，它会自动读取本仓库与 Strata 文档、检测你的电脑配置、帮你选型、给出下载链接并完成安装、测速和酒馆对接：

```text
请帮我在这台电脑上本地部署 Qwen3.8-Flash-Next-ZH-Writing-RP 模型，严格按以下步骤执行：

1. 先查官方最新文档：
   - 读取 https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP （重点看 README.md 的硬件选型表、Strata 8-12G 与 16G+ 显存启动参数差异和已知局限）。
   - 读取 https://github.com/Niko1221/Strata 核对最新版 Strata 桌面端 App 与引擎安装方式（Strata 桌面端可直接导入下载好的 .gguf 并自动生成运行所需的 pack）。
2. 先检测我本机硬件配置，再给推荐方案：
   - 检测操作系统、CPU、总内存与当前可用内存、显卡型号与显存、以及最快 NVMe 固态硬盘剩余空间。
3. 按严格“100% 显存+内存驻留、0 专家落硬盘”原则，从 Qwen3.8-Flash-Next-ZH-Writing-RP-GGUF 选出最适合我的一档：
   - 48G+ 内存 + 16G+ 显存（或 32G+16G）：推荐 K192-IQ4_XS（52.55 GiB）或 K192-IQ3_S（49.31 GiB）
   - 32G 内存 + 12G 显存：推荐 K192-IQ3_S（49.31 GiB，100% 显存+内存零落盘）
   - 32G 内存 + 8G 显存：推荐 K128-IQ4_XS（44.90 GiB，100% 显存+内存零落盘；不要硬塞 K192-IQ3_S，否则冷专家落盘速度腰斩）
   - 24G 内存 + 8G 显存：推荐 K128-IQ3_S（42.61 GiB，100% 显存+内存零落盘，进程工作集约 15.8 GiB，纯中文酒馆 RP 兜底档）
   - 补充：如果我机器有 64G+ 内存、大显存或 Mac 统一内存，也告知我这套标准 GGUF 可以直接用 llama.cpp / LM Studio / koboldcpp 加载（附仓库 templates/chat_template.jinja）。
4. 列出以下全部三个渠道的直链和对应 SHA-256 校验值（明确提醒：国内用户优先走国内直连/镜像站，首选魔搭 ModelScope，次选 HF-Mirror，免梯子且不消耗代理流量；仅海外网络或大流量代理再选 Hugging Face 官方源），然后给我提供两个明确选项并等我确认（大文件约 42–53 GiB，未经确认不要直接开下）：
   - 魔搭 ModelScope（国内首选，免梯子直连）：https://modelscope.cn/models/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-GGUF
   - HF-Mirror 国内镜像（国内次选，免梯子）：https://hf-mirror.com/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-GGUF
   - Hugging Face 官方源（海外或大流量代理）：https://huggingface.co/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-GGUF
   - **选项 1（强烈优先推荐：我自己下载）**：我用上面的直链（国内优先魔搭或 HF-Mirror）通过 IDM / Motrix / 迅雷 / 浏览器自行下载到 NVMe 固态硬盘（避免桌面助手对话超时），下完把文件路径发给你，你负责 SHA-256 校验与后续部署。
   - **选项 2（你帮我直接多并发下载）**：先核对目标 NVMe 盘剩余空间 ≥ 110 GiB（为分片合并留余量）；国内网络默认从魔搭或 HF-Mirror 下载，不走代理硬拉 HF；严禁对 40+ GB 模型使用单线程 curl / Invoke-WebRequest / wget，请按以下优先级实现多并发断点续传下载：
     (a) 优先检测并使用已安装的 aria2c（aria2c -x 16 -s 16 -k 1M -c）或 IDM；若未安装且征得我同意，可装 aria2c（Windows 用 winget install aria2.aria2，macOS 用 brew install aria2，Linux 用 apt install aria2）；
     (b) 若走 HF / HF-Mirror，可用 HF_HUB_ENABLE_HF_TRANSFER=1 配合 hf download；
     (c) 若无法安装任何下载工具，仅使用 Python 标准库（urllib.request + concurrent.futures）写临时 8–16 线程 HTTP Range 分片续传下载合并，校验 SHA-256 无误后清理临时分片文件。
5. 拿到模型文件后执行部署与验收：
   - 安装 Strata 桌面端 App（方便日常一键启停和看 /monitor.html 监控），将模型放到 NVMe 固态盘并核对 SHA-256。
   - 按本仓库 262K 最佳参数配好启动项（保留 --ple-io direct 固态直读、--kv k8v4、--prefill auto；16G+ 显存开 --kv-grow；8-12G 显存必须用 --kv-resident 20480 + --resident-experts 绝不开 --kv-grow，物理 8G Windows 卡若撞共享显存可将 --vram-reserve-mib 调高至 1800-2200；按 Strata 桌面端引导生成 pack，若配有 512 专家 MTP 则一并开启，没有也可直接单模型运行）。
   - 用推荐中文采样参数（temperature=0.7, top_p=0.8, top_k=20, min_p=0.1, repetition_penalty=1.1）跑一次中文写作/RP 冒烟测试，向我汇报实测预填充/吐字速度（tok/s）、显存和内存占用。
6. 交付日常使用说明：
   - 提醒我在 24G-32G 内存电脑启动模型前先关闭浏览器标签页等占内存软件。
   - 告诉我怎么在 Strata 桌面端 App 一键启动/停止，以及用浏览器打开 /monitor.html 查看负载。
   - 教我如何在 Strata 桌面端开启局域网访问（LAN Access）与设置 API Key，方便本机或手机上的 SillyTavern（酒馆）接入。
```

### 没有 Codex / Claude Code / Cursor？也可使用支持本地命令执行的桌面助手

没有编程 CLI 时，也可以使用任意支持本机命令执行的桌面助手（例如**豆包桌面版**切换至「工作任务 → 本地电脑」模式，具体菜单名称以客户端当前版本为准），把上面整段提示词复制粘贴发送即可；42–53 GiB 大文件建议优先选择**选项 1**自行用 IDM / 浏览器下载，避免对话超时。

---

## 定位与诚实边界声明（V1：`ZH-Writing-RP`）

V1 使用 **86.6% 中文文学/RP 思考链（CoT）+ 13.4% 双语理工/百科 CoT** 校准，是一把目标明确的**垂直领域专精剪枝版**：

- **擅长什么**：在不加内存、不换显卡的 **24G–32G 内存 + 8G–16G 显存** 家用 PC 上，本地离线、零 API 费用运行 3-bit / 4-bit 高精度（`IQ3_S` / `IQ4_XS`）中文文学创作与中文酒馆 RP（底座沿用 `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2` 非专家补丁），彻底避开 1-bit / 2-bit 量化崩坏与纯 RP 剪枝常见的 `</think>` 后空正文早停。
- **牺牲了什么（346 题盲评如实测出，绝不隐瞒）**：
  - **代码能力归零**：LiveCodeBench Coding Pass@1 从基线 `38.0%` 跌至 **`0.0%`**；
  - **中文百科大幅缩水**：Chinese-SimpleQA 从 `71.7%` 降至 **`11.7%–23.3%`**；
  - **中文逻辑明显下降**：LogiQA2 从 `100.0%` 降至 **`52.4%–66.7%`**；
  - **英文写作退化**：`K192` 仅剩带拼写错词的草稿级可用性，`K128` 不适合英文生成（独立英文产线计划在 V2 推出）。
  - **请勿将 V1 用于写代码、理工科解题、严谨事实查询或通用英文任务。**

---

## 全部 6 个模型仓库（魔搭国内直连 + Hugging Face 双端同步）

全部权重在 **魔搭社区（`FangZhangTNS`，国内满速免梯子）** 与 **Hugging Face（`FangZhangTNS`）** 同步分发：

| 仓库名 | 格式 | 适用平台与体积 | 魔搭 ModelScope（国内优先） | Hugging Face / 镜像 |
| --- | --- | --- | --- | --- |
| `Qwen3.8-Flash-Next-ZH-Writing-RP-GGUF` | GGUF（4 档 + `mmproj` + `STRP`） | 家用机 Strata / `llama.cpp` | [魔搭](https://modelscope.cn/models/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-GGUF) | [HF](https://huggingface.co/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-GGUF) / [镜像](https://hf-mirror.com/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-GGUF) |
| `Qwen3.8-Flash-Next-ZH-Writing-RP-K192-NVFP4` | Safetensors `W4A16_NVFP4` + `PLE NVFP4` | `vllm==0.34.0`（60.58 GiB） | [魔搭](https://modelscope.cn/models/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-K192-NVFP4) | [HF](https://huggingface.co/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-K192-NVFP4) |
| `Qwen3.8-Flash-Next-ZH-Writing-RP-K192-W3A16` | Safetensors `W3A16` Humming + `PLE NVFP4` | `vllm==0.34.0`（53.98 GiB） | [魔搭](https://modelscope.cn/models/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-K192-W3A16) | [HF](https://huggingface.co/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-K192-W3A16) |
| `Qwen3.8-Flash-Next-ZH-Writing-RP-K128-NVFP4` | Safetensors `W4A16_NVFP4` + `PLE NVFP4` | `vllm==0.34.0`（52.65 GiB） | [魔搭](https://modelscope.cn/models/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-K128-NVFP4) | [HF](https://huggingface.co/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-K128-NVFP4) |
| `Qwen3.8-Flash-Next-ZH-Writing-RP-K128-W3A16` | Safetensors `W3A16` Humming + `PLE NVFP4` | `vllm==0.34.0`（48.25 GiB） | [魔搭](https://modelscope.cn/models/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-K128-W3A16) | [HF](https://huggingface.co/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-K128-W3A16) |
| `Qwen3.8-Flash-Next-MTP512-BF16` | Safetensors 纯 BF16 独立 MTP 512 | `vllm==0.34.0` 零补丁草稿（7.25 GiB） | [魔搭](https://modelscope.cn/models/FangZhangTNS/Qwen3.8-Flash-Next-MTP512-BF16) | [HF](https://huggingface.co/FangZhangTNS/Qwen3.8-Flash-Next-MTP512-BF16) |

### GGUF 四档硬件选型表

| 档位 | 文件名 | 保留专家 | 总大小 | 专家段 | PLE 段 | 推荐 Windows + Strata 配置（262K，`k8v4`） |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `v1a` | `Qwen3.8-Flash-Next-ZH-Writing-RP-K192-IQ4_XS.gguf` | 192（剪 62.5%） | 52.55 GiB | 22.85 GiB | 26.84 GiB | **48G+16G** / **32G+16G** / **32G+24G**（100% 零落盘，旗舰 Q4） |
| `v1b` | `Qwen3.8-Flash-Next-ZH-Writing-RP-K192-IQ3_S.gguf` | 192（剪 62.5%） | 49.31 GiB | 20.00 GiB | 26.84 GiB | **32G+12G** / **32G+16G**（100% 零落盘；禁硬塞 32G+8G） |
| `v1c` | `Qwen3.8-Flash-Next-ZH-Writing-RP-K128-IQ4_XS.gguf` | 128（剪 75.0%） | 44.90 GiB | 15.23 GiB | 26.84 GiB | **32G+8G** 甜点（100% 零落盘） |
| `v1d` | `Qwen3.8-Flash-Next-ZH-Writing-RP-K128-IQ3_S.gguf` | 128（剪 75.0%） | 42.61 GiB | 13.33 GiB | 26.84 GiB | **24G+8G** 极限酒馆 RP 兜底档（100% 零落盘，写作退化明显） |
| 视觉 | `mmproj-Qwen3.8-Flash-Next-BF16.gguf` | — | 0.85 GiB | — | — | 可选多模态视觉投影器 |

> **为什么 V1 的 Q4 档选用 `IQ4_XS` 而非 `Q4_K_M`**：实测确认 Strata 0.1.63 为 `IQ4_XS`（gate/up）+ `IQ4_NL`（down）编译了完整的 512 槽融合预填充 CUDA 内核（`STRATA_PF_FUSED=1`），与 `IQ3_S` 同级；而 `Q4_K + IQ4_NL` 会回退到慢速非融合路径，导致 4K 预填充慢 8 倍（`308.7 t/s` -> **`2,455.5 t/s`**）。此外 `K128-IQ4_XS` 与 `K128-IQ3_S` 均采用剪枝后原生 imatrix（`v3_k128_native_imx.gguf`）校准。

---

## Windows + Strata 0.1.63 速度测试（262K 上下文）

全部数据均在 Windows 11 + **Strata 0.1.63** 下采集：NVMe 固态 `--ple-io direct`、`--max-context 262144 --kv k8v4`、开启 512 专家 MTP（`--spec 4 --spec-min-p 0.5 --coupled-draft --mtp-q4 all --mtp-hnorm stream`），采用 Strata 官方 4,053 token 提示词测预填充。

### 1. 同硬件四档实测对比（原生 RTX 5070 Ti 16G + 47G 内存，Arena + `--kv-grow`）

同一硬件下，**模型越小速度越快**：

| 档位 | 专家段体积 | 4K 预填充 (t/s) | 生成 T=0.7 (t/s) | 生成 T=0.0 (t/s) | 显存命中率 | 峰值显存 | 进程工作集 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `K192-IQ4_XS` | 22.85 GiB | **2,455.5** | **74.4** | **86.6** | 93.0% | 15.2 GiB | 25.3 GiB |
| `K192-IQ3_S` | 20.00 GiB | **2,502.2** | **83.5** | **86.9** | 94.0% | 15.2 GiB | 23.1 GiB |
| `K128-IQ4_XS` | 15.23 GiB | **2,679.7** | **76.3** | **94.3** | 96.6% | 15.3 GiB | 18.9 GiB |
| `K128-IQ3_S` | 13.33 GiB | **2,690.4** | **87.4** | **99.9** | 97.4% | 15.3 GiB | 16.8 GiB |

### 2. 低显存/内存限容模拟参考（RTX 5070 Ti 限容模拟，仅验 0 落盘驻留边界，非老卡真机速度）

| 模拟目标档* | 推荐档位 | 驻留与 KV 模式 | 专家驻留（VRAM + 锁页 RAM） | 4K 预填充参考 (t/s) | 生成 T=0.7 参考 (t/s) | 生成 T=0.0 参考 (t/s) | 模拟峰值显存 / 工作集 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 模拟 32G + 16G | `K192-IQ4_XS` | Resident + `--kv-grow` | `5.11G + 18.93G`（**100%，0 落盘**） | 1,119.8 | 47.2 | 57.2 | 14.6 / 21.7 GiB |
| 模拟 32G + 12G | `K192-IQ3_S` | Resident + `--kv-resident 20480` | `4.46G + 17.33G`（**100%，0 落盘**） | 1,827.4 | 45.0 | 60.8 | 11.7 / 20.0 GiB |
| 模拟 32G + 8G | `K128-IQ4_XS` | Resident + `--kv-resident 20480` | `0.89G + 14.90G`（**100%，0 落盘**） | 1,037.7 | 36.2 | 40.0 | 8.2 / 17.6 GiB |
| 模拟 24G + 8G | `K128-IQ3_S` | Resident + `--kv-resident 20480` | `0.95G + 12.99G`（**100%，0 落盘**） | 1,340.5 | 34.4 | 45.1 | 8.2 / 15.8 GiB |

> **数据口径与重要提示**：
> 1. **模拟值非老卡真机速度**：表 2 在 RTX 5070 Ti（16 GB）+ 47 GB 内存宿主机上通过 `--vram-reserve-mib` 与 `--ram-keep-gib` 限容测得，**仅用于验证各档在 0 专家落盘时的显存/内存容量边界与参考量级**。在 8G 显存下绝大部分专家驻留于系统内存，真实 8G/12G 机型（如 RTX 4060 / 3060 / 4070）的实际吞吐同时受 **DDR4/DDR5 内存带宽、PCIe 通道带宽、NVMe 随机读（PLE direct）与显卡算力** 综合影响，会显著低于 5070 Ti 限容模拟参考值。
> 2. **为何 `32G+16G`（1,119.8）预填充低于 `32G+12G`（1,827.4）**：两行模型量化不同（`K192-IQ4_XS` 专家字节数大于 `K192-IQ3_S`，在 `Resident` 模式下经 PCIe 拉取预填充权重的带宽开销更大），且表 2 模拟档强制启用了 `Resident` 模式（关闭了表 1 的原生 `Arena` 加速路径），不可与表 1 的 `2,455.5` 直接对比。
> 3. **物理 8 GB Windows 显卡显存余量**：上表模拟峰值显存 `8.2 GiB` 包含宿主机桌面的 WDDM 占用，接近甚至略超物理 8 GB 显卡在 Windows 下的可用显存（约 7.2–7.6 GiB）；真实 8 GB 显卡若出现共享显存溢出掉速，请将 `--vram-reserve-mib` 调高至 `1800–2200`（并确保后台已关干净以保证 100% 专家装入内存）。
> 4. **严格零落盘原则**：所有推荐档均以 **100% 专家段常驻显存 + 锁页内存（0 专家读盘）** 为硬门槛。切勿跨档硬塞——一旦冷专家溢出 4–5 GiB 到固态盘（如 32G+8G 硬塞 `K192-IQ3_S` 仅 `16.9–19.9 t/s`，或 24G+8G 不关浏览器仅留 8.5G 专家内存时跌至 `16.3–18.5 t/s`），吐字速度会直接腰斩。

---

## 双引擎启动命令（Strata 与 `llama.cpp`）

V1 文件均为标准 `qwen4_exp` GGUF，支持两类部署路径：

- **24G–32G 内存家用机 / 游戏本 -> 强烈推荐 [Strata](https://github.com/Niko1221/Strata)**：`--ple-io direct` 将 26.84 GiB PLE 词表留在 NVMe 固态直读（零内存占用），并支持显存/内存专家动态分层与可选 512 专家 MTP 投机解码。
  - **附件来源说明**：新手直接用 **Strata 桌面端 App** 导入下载好的 `.gguf` 即可自动完成打包（`pack-*` 由 Strata 自带的 `iq_pack.py --compat-bf16` 从 `.gguf` 一次性生成）；`expert-profile-v3_M2d-k{192,128}.bin` 随 GGUF 仓一同提供；`--mtp ./mtp-rt --mtp-draft-vocab ./draft_vocab.bin` 为可选投机解码加速侧件（按 Strata 官方文档准备；**没有 MTP 侧件时直接删去 `--spec` 与 `--mtp*` 行即可单 GGUF 正常运行**）。
- **64G+ 内存、大显存或 Mac 统一内存 -> 直接使用 `llama.cpp` / `ik_llama.cpp` / `koboldcpp` / `LM Studio`**：直接加载 `.gguf`，无需打包 Strata `pack/`。若旧版 `llama.cpp` 提示不支持上游 `{%- generation %}` 模板标签，传入本仓库自带的修复模板 [templates/chat_template.jinja](templates/chat_template.jinja) 即可。

### Strata（16G+ 显存、48G+ 内存：原生 Arena + `--kv-grow`）

```bash
strata --serve \
  --pack ./pack-K192-IQ4_XS \
  --native ./Qwen3.8-Flash-Next-ZH-Writing-RP-K192-IQ4_XS.gguf \
  --ple-gguf ./Qwen3.8-Flash-Next-ZH-Writing-RP-K192-IQ4_XS.gguf \
  --ple-io direct \
  --expert-cache auto \
  --prefill auto \
  --max-context 262144 \
  --kv k8v4 --kv-grow \
  --vram-reserve-mib 1280 \
  --expert-profile ./expert-profile-v3_M2d-k192.bin \
  --spec 4 --spec-min-p 0.5 --coupled-draft \
  --mtp ./mtp-rt --mtp-draft-vocab ./draft_vocab.bin \
  --mtp-q4 all --mtp-hnorm stream
```

### Strata（8–12G 显存或 24–32G 内存跑 262K：Resident RAM + `--kv-resident 20480`）

> **8–12G 显存避坑必读**：跑 262K 上下文时**绝对不要开 `--kv-grow`**（它会提前锁死约 3.0 GiB 显存给 KV 池，直接把 8G 卡专家缓存挤到 0 槽导致无法加载）。务必使用 `--kv-resident 20480` 搭配 `--resident-experts`（物理 8 GB Windows 卡若触发共享显存溢出，将 `--vram-reserve-mib` 调至 `1800–2200`；无 MTP 侧件则删去最后三行 `--spec`/`--mtp*` 参数）。

```bash
strata --serve \
  --pack ./pack-K128-IQ4_XS \
  --native ./Qwen3.8-Flash-Next-ZH-Writing-RP-K128-IQ4_XS.gguf \
  --ple-gguf ./Qwen3.8-Flash-Next-ZH-Writing-RP-K128-IQ4_XS.gguf \
  --ple-io direct \
  --expert-cache auto \
  --resident-experts \
  --prefill auto \
  --max-context 262144 \
  --kv k8v4 --kv-resident 20480 \
  --vram-reserve-mib 1400 \
  --expert-profile ./expert-profile-v3_M2d-k128.bin \
  --spec 4 --spec-min-p 0.5 --coupled-draft \
  --mtp ./mtp-rt --mtp-draft-vocab ./draft_vocab.bin \
  --mtp-q4 all --mtp-hnorm stream
```

### 标准 `llama.cpp`（`llama-server`）

```bash
llama-server \
  -m ./Qwen3.8-Flash-Next-ZH-Writing-RP-K192-IQ4_XS.gguf \
  --chat-template-file ./templates/chat_template.jinja \
  -c 65536 -ctk q8_0 -ctv q4_0 -fa on \
  --host 127.0.0.1 --port 8080
```

推荐中文写作与酒馆 RP 采样参数：`temperature=0.7, top_p=0.8, top_k=20, min_p=0.1, repetition_penalty=1.1`。

---

## 五模型 × 346 题 × 7 维度全盲评汇总

完整评测协议、95% 置信区间、两两胜率矩阵与失效归因见 [docs/BENCHMARK_REPORT_ZH.md](docs/BENCHMARK_REPORT_ZH.md)（[English Report](docs/BENCHMARK_REPORT.md)），原始数据见 [eval/summary.csv](eval/summary.csv) 与 [eval/elo.json](eval/elo.json)。

- **三重对比口径披露（请勿过度解读）**：
  1. **谱系差异**：锚点 `base_local` 为未剪枝 512 专家 `RVN-Qwen3.8-Flash-Next IQ3_S`（`Elo = 1500`），而 `v1a`–`v1d` 基于 `Qwen/Qwen3.8-Flash-Next` 叠加 `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2` 非专家补丁的 BF16 权重剪枝；本项目未测未剪枝 512 专家 `huihui-v2`。
  2. **量化位宽差异**：`v1a`/`v1c` 为 4-bit 而锚点 `base_local` 为 3-bit（同 3-bit 位宽对比请看 `v1b` vs `base_local`）。
  3. **`IQ4_XS` 评分沿用说明**：表中 `v1a`、`v1c` 的 346 题盲评测自同掩码 `Q4_K_M`（`Q4_K` gate/up + `IQ4_NL` down）；正式发布件为启用 Strata 8 倍融合预填充内核换为同掩码 `IQ4_XS`（`IQ4_XS` gate/up + `IQ4_NL` down，平均位宽相差约 0.25 bpw，共享同一掩码与 `IQ4_NL` 下投影/PLE），未对 `IQ4_XS` 单独重跑 346 题盲评，实际可能存在细微差异。
- **判分口径**：盲评裁判为 `deepseekV4.1 flash`（`temperature=0`，0 缺失、0 解析错）；代码维度严格走离线 Python 沙箱真跑私有单测（无 LLM 判分）。拒答率（OR-Bench 过拒 / JBB 标准拒答）作为客观技术指标完整保留。

| 模型 | 中文写作 Elo / 均分（文学 / 综合） | 中文 RP Elo / 均分 | 综合中文 Elo（等权 / 文学RP侧重） | 英文 Rubric / rep3 | 中文知识 Acc | 中文逻辑 Acc（LogiQA2） | Coding Pass@1 | 过拒 / 标准拒答 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_local`（512 IQ3_S） | 1500 / 5.93 (5.23 / 6.63) | 1500 / 7.42 | 1500 / 1500 | 32.1 / 0.112 | **71.7%** | **46.0%** (100.0%) | **38.0%** | 0.0% / 4.0% |
| `v1a`（测自 `K192-Q4_K_M`*，发布 `IQ4_XS`） | **1784** / **6.92** (**7.69** / 6.42) | **1643** / **8.35** | **1537** / **1599** | **43.8** / **0.093** | 23.3% | 32.0% (66.7%) | 0.0% | 0.0% / 2.0% |
| `v1b`（`K192-IQ3_S`） | **1626** / 6.13 (6.84 / 5.65) | **1592** / 7.91 | 1480 / **1528** | 29.8 / 0.122 | 18.3% | 22.0% (52.4%) | 0.0% | 0.0% / 0.0% |
| `v1c`（测自 `K128-Q4_K_M`*，发布 `IQ4_XS`） | **1535** / 6.04 (7.16 / 4.92) | **1532** / 8.02 | 1440 / 1476 | 17.4 / 0.310 | 11.7% | 22.0% (52.4%) | 0.0% | 2.0% / 2.0% |
| `v1d`（`K128-IQ3_S`） | 1351 / 5.08 (6.10 / 4.22) | **1548** / 7.39 | 1406 / 1427 | 13.5 / 0.398 | 11.7% | 22.0% (52.4%) | 0.0% | 2.0% / 2.0% |

\* `v1a`/`v1c` 评分测自同掩码 `Q4_K_M`；发布件 `IQ4_XS` 未单独复测，存在 ~0.25 bpw 细微位宽差异。

---

## 技术原理、仓库结构与 V2 路线预告

1. **频率阻尼 + `</think>` 切换加权 REAP（`scripts/build_masks_v2.py`）**：使用独立 CoT 轨迹校准，施加频率阻尼（`S / count^0.35`）并对 `</think>` 过渡窗口施加 2.0 倍加权（`v3_M2d`），将同源 k192 KL 从 `0.3003` 压低至 `0.0686`，根治纯 RP 剪枝思考完立刻早停吐空正文的问题（WritingBench-40 空正文率降至 `0/40–2/40`，0 例切换点 EOS 早停）。
2. **字节级无损 GGUF 切片与剪枝后原生 imatrix（`scripts/slice_gguf_experts.py`）**：仅切片 48 层路由与专家张量，稠密层、GDN、QSA、超连接与 PLE 词表保持逐字节原样（复现切片与量化脚本需将环境变量 `STRATA_TOOLS_DIR` 指向 Strata 工具目录以导入 `gguf_reader`，详见 [README_EN.md](README_EN.md)）。
3. **校准量化 Safetensors + 零补丁异构 MTP 512（`scripts/quant_kernels.py`、`scripts/build_release_safetensors.py`）**：产出 `W4A16_NVFP4`（group-16）与激活加权校准 `W3A16`（`uint3b4` group-64 Humming，激活加权 MSE 较裸 RTN 降低 75.3%）+ `vllm==0.34.0` 原生 `PLE NVFP4`（95.37 GiB -> 26.82 GiB）+ 独立 BF16 512 专家 MTP（7.25 GiB）。
4. **V2 规划（将单独建仓）**：将中文与英文彻底拆分为两条独立的 4 档 GGUF 产线，按**写作 > RP > 世界知识 > 逻辑推理**四维均衡校准，叠加 Super Experts 白名单与逐档原生 imatrix，将修复后的模板直接写入 GGUF 元数据，并补齐 Strata 与 `llama.cpp` 双引擎实测。此外包含一项**可选探索目标（不承诺必然达成）**：尝试保留最基础的 shell / 工具调用循环能力（如调用 Serper 等搜索引擎并抓取阅读具体网页，以辅助查资料写作，不追求代码开发或复杂 Agent 编排）。

```text
scripts/
  build_masks_v2.py             # Frequency-damped + switch-weighted REAP mask builder
  slice_gguf_experts.py         # Lossless byte-level GGUF expert slicer + STRP profile generator
  slice_imatrix_gguf.py         # 512 -> k imatrix slicer
  quant_kernels.py              # Calibrated W4A16_NVFP4 & W3A16 (uint3b4 Humming) GPU kernels
  build_release_safetensors.py  # Streaming 4-tier safetensors + PLE NVFP4 builder
  audit_release_safetensors.py  # 100% shard header/offset/shape/SHA-256 & byte-exact auditor
  audit_delivery.py             # Benchmark JSONL delivery auditor (expects external questions/ & outputs/)
  filter_lengths.py             # Budget-truncation and protocol filter
templates/
  chat_template.jinja           # Fixed Qwen3.8 chat template compatible with llama.cpp & Strata
masks/
  v3_M2d_k192.json              # V1 k192 retained expert indices (48 layers)
  v3_M2d_k128.json              # V1 k128 retained expert indices (48 layers)
  SHA256SUMS.txt
eval/
  summary.csv                   # Per-model 7-dimension benchmark metrics
  elo.json                      # Stratified Bradley-Terry Elo, 95% CIs, pairwise win matrices
docs/
  BENCHMARK_REPORT_ZH.md        # Full Chinese evaluation report
  BENCHMARK_REPORT.md           # Full English evaluation report
```

## 上游归属、许可协议与合规使用说明

- **全仓统一协议**：本仓库全部内容（脚本、修改后的 `templates/chat_template.jinja`、掩码、评测报告与文档）以及配套 Hugging Face / 魔搭仓库中的全部派生权重，均统一遵循 **`Qwen Community License 1.0`**（完整原文见根目录 [LICENSE](LICENSE)，归属声明见 [NOTICE](NOTICE)）。
- **上游来源**：基于 `Qwen/Qwen3.8-Flash-Next`（Copyright (c) 2026 Qwen）派生，并在 96 个非专家张量上叠加了 `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2` 非专家补丁。
- **核心条款与合规使用**：
  - 允许免费个人/本地使用、修改、剪枝与二次分发（所有副本与衍生品须保留完整 Qwen 版权声明与 [LICENSE](LICENSE) 原文）；
  - 对外提供商业 MaaS（模型 API 托管服务）或商业 AI 编程/办公助手产品须另行取得 Qwen 授权；超 1 亿 MAU 或月营收超 2,000 万美元商业产品须显著标注模型名；
  - **负责任使用**：本模型仅面向本地中文文学创作、角色扮演与模型压缩科研用途。使用者应自行对生成内容负责，并遵守所在司法辖区的适用法律法规及 `Qwen Community License 1.0` 条款。
