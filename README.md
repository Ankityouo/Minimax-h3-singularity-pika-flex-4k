# MiniMax H3 Singularity v1.3 Realistic Workflow + 3D Latent Upscaler + Face Refine + ReCaVSR 4K

Ready-to-run ComfyUI workflow package with:
- **Workflow JSON** ([`workflows/MiniMax_H3_Realistic_Workflow.json`](./workflows/MiniMax_H3_Realistic_Workflow.json)) featuring a clickable **Model, LoRA & Small-Model Download Box** (`MarkdownNote`) on the far-left side of the canvas.
- **All bundled & GitHub custom nodes** required to load the workflow with zero missing nodes.
- **Hardware-aware installer** (`install.py`, `install.bat`, `install.sh`) + **`SKILL.md` guide** so any AI coding/hardware agent can inspect your GPU/RAM/disk and install everything automatically.

---

## Option 1: Install with Any AI Agent (Hardware-Aware — Copy & Paste)

Using **Antigravity**, **Claude Code**, **Cursor**, **Windsurf**, **Codex**, or any AI agent with terminal access? Paste this prompt:

```text
Follow the instructions in https://github.com/Ankityouo/Minimax-h3-singularity-pika-flex-4k/blob/main/SKILL.md to inspect my hardware, detect my ComfyUI folder, check which custom nodes and models I already have, and install this workflow cleanly without re-downloading existing files. Ask me to confirm the install mode (recommended, core, full, or nodes-only) before downloading large models.
```

---

## Option 2: One-Click Script (`install.bat` / `install.sh` / `install.py`)

```bash
git clone https://github.com/Ankityouo/Minimax-h3-singularity-pika-flex-4k.git
cd Minimax-h3-singularity-pika-flex-4k
```

- **Windows:** Double-click `install.bat` (or run `py install.py`)
- **macOS / Linux:** Run `./install.sh` (or `python3 install.py`)

### Useful CLI Commands
```bash
# 1. Check hardware, ComfyUI path, and what is already installed (no changes made)
python3 install.py --mode recommended --dry-run

# 2. Install ONLY custom nodes + bundled nodes + workflow JSON
python3 install.py --mode nodes-only --comfyui-path "D:\ComfyUI" --yes

# 3. Full unattended recommended install (nodes + models + workflow)
python3 install.py --mode recommended --comfyui-path "D:\ComfyUI" --yes
```

---

## Option 3: Manual Setup

### 1. Custom Nodes

#### A. GitHub Custom Node Packs (clone into `ComfyUI/custom_nodes/` and install each `requirements.txt`)

| Pack | Repository | Workflow Nodes |
|---|---|---|
| **ComfyUI-PlagueKind-Nodes** | https://github.com/PlagueKind/ComfyUI-PlagueKind-Nodes | `H3AdaLNLoRAFix`, `H3UpscaleSizeLD`, `MMH3LatentUpscaleParams`, `MMH3LatentUpscaleWithModelParams`, `MMH3SpatialSplitParams`, `MMH3TemporalSplitParams`, `MMH3UltimateUpscale` |
| **ComfyUI-H3-FaceRefine** | https://github.com/Carasibana/ComfyUI-H3-FaceRefine | `H3FaceTrackCrop`, `H3FaceStitch`, `H3InjectVideoLatent`, `H3PerFrameDenoise` |
| **ComfyUI-ReCaVSR** | https://github.com/PedroMarinhoDev/ComfyUI-ReCaVSR | `ReCaVSRLoader`, `ReCaVSRUpscale` |
| **rgthree-comfy** | https://github.com/rgthree/rgthree-comfy | `Power Lora Loader (rgthree)` |
| **ComfyUI-Pixaroma** | https://github.com/pixaroma/ComfyUI-Pixaroma | `PixaromaMonitor`, `PixaromaRunTimer` |

#### B. Bundled Custom Nodes (included in [`custom_nodes/`](./custom_nodes))
Copy both folders from `custom_nodes/` in this repository into your `ComfyUI/custom_nodes/` folder:
- **`comfyui-h3-take`** — provides `H3TakeSave`, `H3TakeLoad`
- **`pika-h3-lowram`** — provides `H3FaceKeepAudio`, `H3FaceShotFilter`

---

### 2. Models, LoRAs & Small Models

#### Core Models, VAEs, LoRAs & 3D Latent Upscaler

| File | ComfyUI Folder | Direct Download |
|---|---|---|
| `Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors` | `models/diffusion_models/` | [Download](https://huggingface.co/WarmBloodAban/Minimax-h3_Singularity/resolve/main/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors) |
| `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `models/text_encoders/` | [Download](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) |
| `minimax_h3_video_vae_fp16.safetensors` | `models/vae/` | [Download](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors) |
| `minimax_h3_audio_vae_fp32.safetensors` | `models/vae/` | [Download](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors) |
| `pika_h3_flex_ref2va_comfy_bf16.safetensors` | `models/loras/` | [Download](https://huggingface.co/Pika-Labs/Pika-H3-Flex/resolve/main/comfy/loras/pika_h3_flex_ref2va_comfy_bf16.safetensors) |
| `pika_h3_flex_fl2va_comfy_bf16.safetensors` | `models/loras/` | [Download](https://huggingface.co/Pika-Labs/Pika-H3-Flex/resolve/main/comfy/loras/pika_h3_flex_fl2va_comfy_bf16.safetensors) |
| `h3-realism-people-t2v-i2v-r2v.safetensors` | `models/loras/` | [Download](https://huggingface.co/fal/MiniMax-H3-Realism-People-LoRA/resolve/main/h3-realism-people-t2v-i2v-r2v.safetensors) |
| `minimax_h3_singularity_v2_lora_avg_rank_351_bf16.safetensors` *(optional, off by default)* | `models/loras/` | [Download](https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/loras/minimax_h3_singularity_v2_lora_avg_rank_351_bf16.safetensors) |
| `minimax_h3_latent_upscaler_3d_fp16.safetensors` | `models/latent_upscale_models/` | [Download](https://huggingface.co/Konteni2/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_3d_fp16.safetensors) · [Official Repo](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) |

#### Face Refiner Small Models

| File | ComfyUI Folder | Direct Download |
|---|---|---|
| `face_yolov8m.pt` | `models/ultralytics/bbox/` | [Download](https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8m.pt) |
| `buffalo_l.zip` *(extract `.onnx` files into `buffalo_l/`)* | `models/insightface/models/buffalo_l/` | [Download](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip) |

#### ReCaVSR Video Upscaler Models

| File | ComfyUI Folder | Direct Download |
|---|---|---|
| `transformer_int8_convrot.safetensors` | `models/recavsr/` | [Download](https://huggingface.co/PedroMarinhoDev/ReCaVSR-ComfyUI/resolve/main/recavsr/transformer_int8_convrot.safetensors) |
| `flashdecoder.safetensors` | `models/recavsr/` | [Download](https://huggingface.co/kopper/ReCaVSR/resolve/main/flashdecoder.safetensors) |
| `prompt.safetensors` | `models/recavsr/` | [Download](https://huggingface.co/kopper/ReCaVSR/resolve/main/prompt.safetensors) |

---

### 3. Load the Workflow
Copy [`workflows/MiniMax_H3_Realistic_Workflow.json`](./workflows/MiniMax_H3_Realistic_Workflow.json) into `ComfyUI/user/default/workflows/` (or drag & drop it onto the ComfyUI canvas).
