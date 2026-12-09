---
name: install-Minimax-h3-singularity-pika-flex-4k
description: >-
  Install the MiniMax H3 Singularity v1.3 Realistic ComfyUI workflow (with Pika H3 Flex, 3D Latent Upscaler, Face Refine, and ReCaVSR 4K), all required Git + bundled custom nodes, and models onto a local machine after checking hardware and existing files.
---

# AI Agent Hardware Installation Guide — MiniMax H3 Realistic Workflow

Use this skill when a user asks you (any coding or system agent with shell/filesystem access) to install `https://github.com/Ankityouo/Minimax-h3-singularity-pika-flex-4k` on their PC or server.

## Rules for the Agent

1. **Check hardware and existing files first — never overwrite or re-download existing models or custom nodes.**
   - Inspect GPU VRAM (`nvidia-smi`), system RAM, and free disk space (`~50 GB` needed if downloading all recommended models from scratch).
   - `install.py` automatically scans `ComfyUI/models`, `ComfyUI-Shared/models` (ComfyUI Desktop), and `extra_model_paths.yaml` before downloading anything.
2. **Let the user choose the install mode** (unless they already specified):
   - `recommended`: All custom nodes + Core models + Face Refine (`face_yolov8m.pt`, `buffalo_l`) + ReCaVSR 4K + Workflow.
   - `core`: All custom nodes + Core models (DiT, Text Encoder, Video/Audio VAE, Pika & Realism LoRAs, 3D Latent Upscaler) + Workflow.
   - `full`: `recommended` + optional `minimax_h3_singularity_v2_lora_avg_rank_351_bf16.safetensors` (~3.3 GB).
   - `nodes-only`: Installs all 5 GitHub custom node packs + 2 bundled custom node folders (`comfyui-h3-take`, `pika-h3-lowram`) + copies the workflow JSON (zero model downloads).

---

## Step-by-Step Procedure for Hardware Agents

### Step 1: Clone the repository into a working folder
Do **not** clone this repo inside `ComfyUI/custom_nodes/`. Clone it to a temporary or projects folder:

```bash
git clone https://github.com/Ankityouo/Minimax-h3-singularity-pika-flex-4k.git
cd Minimax-h3-singularity-pika-flex-4k
```

### Step 2: Check hardware, locate ComfyUI, and run `--dry-run`
Locate the user's ComfyUI directory (contains `main.py` and `comfy/`):
- **Windows ComfyUI Desktop:** `%LOCALAPPDATA%\Comfy-Desktop\ComfyUI-Installs\*\ComfyUI`
- **Windows Portable:** `ComfyUI_windows_portable\ComfyUI`
- **macOS / Linux:** `~/ComfyUI` or ask the user if in a custom drive/directory.

Run a dry-run first (`py` on Windows, `python3` on macOS/Linux):

```bash
python3 install.py --mode recommended --dry-run --yes
# or specify the ComfyUI path explicitly:
python3 install.py --comfyui-path "/path/to/ComfyUI" --mode recommended --dry-run --yes
```

Report to the user:
1. Detected GPU VRAM, free disk space, ComfyUI path, and Python environment.
2. Which custom nodes are **already present (skipped)** vs **will be cloned/copied**.
3. Which models are **already cached (skipped)** vs **will be downloaded** and total download size.
4. Confirm which mode (`recommended`, `core`, `full`, or `nodes-only`) they want before starting large downloads.

### Step 3: Execute the installation

```bash
python3 install.py --comfyui-path "/path/to/ComfyUI" --mode <MODE> --yes
```

What `install.py` does:
- Clones missing GitHub custom node packs (`ComfyUI-PlagueKind-Nodes`, `rgthree-comfy`, `ComfyUI-Pixaroma`, `ComfyUI-H3-FaceRefine`, `ComfyUI-ReCaVSR`) with `--depth 1` and installs their `requirements.txt` into ComfyUI's Python environment.
- Copies the 2 bundled custom nodes (`custom_nodes/comfyui-h3-take` and `custom_nodes/pika-h3-lowram`) into `ComfyUI/custom_nodes/`.
- Downloads only missing models using HTTP Range resume (`.part` files) into `ComfyUI/models/...`, and extracts `buffalo_l.zip` into `ComfyUI/models/insightface/models/buffalo_l/`.
- Copies `workflows/MiniMax_H3_Realistic_Workflow.json` into `ComfyUI/user/default/workflows/`.

### Step 4: Post-install hardware & verification checks
1. Confirm `ComfyUI/user/default/workflows/MiniMax_H3_Realistic_Workflow.json` exists.
2. Verify critical Python packages in ComfyUI's Python (`ultralytics`, `insightface`, `onnxruntime-gpu` or `onnxruntime`, `scenedetect`, `triton` / `triton-windows` for ReCaVSR speed).
3. Tell the user to **restart ComfyUI** so newly installed custom nodes register, then load **`MiniMax_H3_Realistic_Workflow.json`** from Workflows.
4. Hardware tips to share if the user runs on 16 GB VRAM / ~24 GB RAM:
   - Keep `megapixels` at `0.4–0.7` for Pass 1 (`480P–640P`) and leave `STEP = false` until you get a take you want to upscale.
   - Then set `STEP = true` to run Pass 2 (3D latent upscale) without re-running Pass 1.
   - Notice the far-left `MarkdownNote` inside the workflow also contains clickable direct links for every model and folder.
