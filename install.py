#!/usr/bin/env python3
"""Hardware-aware installer for the MiniMax H3 Singularity Realistic ComfyUI workflow.

Zero third-party dependencies required to run; uses only the Python standard library.
Checks local GPU/RAM/disk, ComfyUI installations, custom nodes, and already-downloaded
models (including ComfyUI Desktop shared models and extra_model_paths.yaml) so nothing is
re-downloaded unnecessarily.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = REPO_ROOT / "manifest.json"

MODE_TIERS = {
    "nodes-only": set(),
    "core": {"core"},
    "recommended": {"core", "upscale_4k", "face_refine"},
    "full": {"core", "upscale_4k", "face_refine", "optional_lora"},
}


def fmt_bytes(num: int | float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num) < 1024.0:
            return f"{num:.2f} {unit}"
        num /= 1024.0
    return f"{num:.2f} PB"


def inspect_hardware(target_path: Path) -> None:
    """Print basic CPU/GPU/RAM/disk info so users or AI agents can verify hardware fit."""
    print(f"OS / Arch   : {platform.system()} {platform.release()} ({platform.machine()})")
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            for idx, line in enumerate(out.splitlines()):
                print(f"GPU {idx}       : {line.strip()}")
    except Exception:
        print("GPU         : nvidia-smi not available (check CUDA/PyTorch manually)")

    try:
        usage = shutil.disk_usage(target_path if target_path.exists() else REPO_ROOT)
        print(f"Disk Free   : {fmt_bytes(usage.free)} (at {target_path})")
    except Exception:
        pass


def is_comfyui_dir(path: Path) -> bool:
    return path.is_dir() and (path / "main.py").is_file() and (path / "comfy").is_dir()


def discover_comfyui_paths() -> list[Path]:
    """Find candidate ComfyUI directories on Windows, macOS, and Linux."""
    candidates: list[Path] = []
    home = Path.home()

    direct_checks = [
        Path.cwd(),
        Path.cwd() / "ComfyUI",
        home / "ComfyUI",
        home / "Documents" / "ComfyUI",
        home / "Desktop" / "ComfyUI",
        home / "ComfyUI_windows_portable" / "ComfyUI",
        Path("C:/ComfyUI"),
        Path("C:/ComfyUI_windows_portable/ComfyUI"),
        Path("D:/ComfyUI"),
        Path("D:/ComfyUI_windows_portable/ComfyUI"),
        Path("E:/ComfyUI"),
        Path("E:/ComfyUI_windows_portable/ComfyUI"),
    ]
    for c in direct_checks:
        if is_comfyui_dir(c) and c.resolve() not in [x.resolve() for x in candidates]:
            candidates.append(c)

    desktop_roots = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Comfy-Desktop" / "ComfyUI-Installs",
        home / "AppData" / "Local" / "Comfy-Desktop" / "ComfyUI-Installs",
        home / "Library" / "Application Support" / "Comfy-Desktop" / "ComfyUI-Installs",
        home / ".local" / "share" / "Comfy-Desktop" / "ComfyUI-Installs",
    ]
    for root in desktop_roots:
        if root.is_dir():
            for child in root.iterdir():
                c = child / "ComfyUI"
                if is_comfyui_dir(c) and c.resolve() not in [x.resolve() for x in candidates]:
                    candidates.append(c)

    return candidates


def detect_comfy_python(comfy_dir: Path) -> str:
    """Locate the Python executable that runs ComfyUI (venv, portable, or current interpreter)."""
    rel_candidates = [
        comfy_dir / ".venv" / "Scripts" / "python.exe",
        comfy_dir / ".venv" / "bin" / "python",
        comfy_dir / "venv" / "Scripts" / "python.exe",
        comfy_dir / "venv" / "bin" / "python",
        comfy_dir.parent / "python_embeded" / "python.exe",
        comfy_dir.parent / "python_embedded" / "python.exe",
        comfy_dir.parent / ".venv" / "Scripts" / "python.exe",
        comfy_dir.parent / ".venv" / "bin" / "python",
    ]
    for cand in rel_candidates:
        if cand.is_file():
            return str(cand)
    return sys.executable


def parse_extra_model_dirs(comfy_dir: Path) -> list[Path]:
    """Extract base_path and folder paths from extra_model_paths.yaml without requiring PyYAML."""
    dirs: list[Path] = []
    for yaml_path in (comfy_dir / "extra_model_paths.yaml", comfy_dir.parent / "extra_model_paths.yaml"):
        if not yaml_path.is_file():
            continue
        text = yaml_path.read_text(encoding="utf-8", errors="ignore")
        base_paths = re.findall(r"^\s*base_path\s*:\s*(.+)$", text, flags=re.M)
        for bp in base_paths:
            bp_clean = bp.strip().strip("\"'")
            p = Path(bp_clean)
            if p.is_dir():
                dirs.append(p)
                if (p / "models").is_dir():
                    dirs.append(p / "models")
    return dirs


def collect_model_roots(comfy_dir: Path) -> list[Path]:
    """Collect all directories where ComfyUI models could already be stored."""
    roots: list[Path] = []
    candidates = [comfy_dir / "models"]

    if comfy_dir.parent.parent.name == "ComfyUI-Installs":
        shared_models = comfy_dir.parent.parent.parent / "ComfyUI-Shared" / "models"
        candidates.append(shared_models)

    candidates.extend(parse_extra_model_dirs(comfy_dir))

    seen = set()
    for p in candidates:
        if p.is_dir():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                roots.append(p)
    return roots


def find_existing_model(model: dict, model_roots: list[Path]) -> Path | None:
    """Return existing file/extracted-dir path if the model is already installed."""
    filename = model["filename"]
    subdirs = [model["target_subdir"]] + list(model.get("alt_subdirs", []))
    extract_dir = model.get("extract_dir")

    for root in model_roots:
        for sub in subdirs:
            sub_dir = root / sub
            if extract_dir:
                extracted = sub_dir / extract_dir
                if extracted.is_dir() and any(extracted.iterdir()):
                    return extracted
            exact = sub_dir / filename
            if exact.is_file() and exact.stat().st_size > 1024:
                return exact

        if not extract_dir:
            for match in root.rglob(filename):
                if match.is_file() and match.stat().st_size > 1024 and ".cache" not in match.parts:
                    return match
    return None


def find_existing_node_dir(node: dict, custom_nodes_dir: Path) -> Path | None:
    """Case-insensitive check for an existing custom node folder or any of its aliases."""
    names = [node["folder"]] + list(node.get("alt_folders", []))
    lowered = {n.lower() for n in names}
    if not custom_nodes_dir.is_dir():
        return None
    for entry in custom_nodes_dir.iterdir():
        if entry.is_dir() and entry.name.lower() in lowered:
            return entry
    return None


def run_cmd(cmd: list[str], cwd: Path | None = None) -> int:
    print(f"  > {' '.join(cmd)}")
    try:
        proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
        return proc.returncode
    except FileNotFoundError:
        return 127


def install_repo_via_zip(git_url: str, target_dir: Path) -> bool:
    """Fallback when git is unavailable: download GitHub HEAD.zip and extract into target_dir."""
    base_url = git_url[:-4] if git_url.endswith(".git") else git_url
    zip_url = f"{base_url.rstrip('/')}/archive/HEAD.zip"
    tmp_zip = target_dir.parent / f".{target_dir.name}.tmp.zip"
    print(f"  [ZIP FALLBACK] Downloading {zip_url}...")
    if not download_file(zip_url, tmp_zip):
        return False
    try:
        tmp_extract = target_dir.parent / f".{target_dir.name}.tmp_extract"
        if tmp_extract.exists():
            shutil.rmtree(tmp_extract)
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            zf.extractall(tmp_extract)
        entries = [p for p in tmp_extract.iterdir() if p.is_dir()]
        src_root = entries[0] if len(entries) == 1 else tmp_extract
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.move(str(src_root), str(target_dir))
        if tmp_extract.exists():
            shutil.rmtree(tmp_extract, ignore_errors=True)
        return True
    except Exception as e:
        print(f"  [ERROR] Failed extracting {tmp_zip.name}: {e}")
        return False
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)


def install_requirements(node_dir: Path, py_exe: str, extra_pkgs: list[str] | None = None) -> None:
    req = node_dir / "requirements.txt"
    if req.is_file() and req.read_text(encoding="utf-8", errors="ignore").strip():
        rc = run_cmd([py_exe, "-m", "pip", "install", "-r", str(req)])
        if rc != 0:
            print(f"  [WARN] pip install -r {req.name} returned exit code {rc}; continuing.")
    if extra_pkgs:
        run_cmd([py_exe, "-m", "pip", "install", *extra_pkgs])


def download_file(url: str, dest: Path, expected_size: int | None = None) -> bool:
    """Download a file with HTTP Range resume and atomic .part rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    existing_part = part.stat().st_size if part.is_file() else 0
    headers = {"User-Agent": "Mozilla/5.0 (ComfyUI-Workflow-Installer)"}
    if existing_part > 0:
        headers["Range"] = f"bytes={existing_part}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            status = getattr(resp, "status", 200)
            content_type = resp.headers.get("Content-Type", "")
            if "text/html" in content_type.lower():
                print(f"  [ERROR] Received HTML page instead of binary from {url}")
                return False

            if status == 206 and existing_part > 0:
                mode = "ab"
                downloaded = existing_part
                total = existing_part + int(resp.headers.get("Content-Length", "0") or 0)
            else:
                mode = "wb"
                downloaded = 0
                total = int(resp.headers.get("Content-Length", "0") or 0) or (expected_size or 0)

            chunk_size = 1024 * 1024
            last_pct = -5
            with open(part, mode) as out:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int(downloaded * 100 / total)
                        if pct >= last_pct + 5 or downloaded == total:
                            last_pct = pct
                            print(f"\r    {dest.name}: {pct}% ({fmt_bytes(downloaded)} / {fmt_bytes(total)})", end="", flush=True)
                    else:
                        print(f"\r    {dest.name}: {fmt_bytes(downloaded)}", end="", flush=True)
            print()

        os.replace(part, dest)
        return True
    except urllib.error.HTTPError as e:
        print(f"\n  [ERROR] HTTP {e.code} downloading {url}: {e.reason}")
        return False
    except Exception as e:
        print(f"\n  [ERROR] Failed downloading {url}: {e}")
        return False


def extract_zip_smart(zip_path: Path, parent_dir: Path, extract_dir_name: str) -> None:
    """Extract zip into parent_dir/extract_dir_name without double-nesting."""
    extract_target = parent_dir / extract_dir_name
    extract_target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n for n in zf.namelist() if n and not n.endswith("/")]
        prefixed = all(n.startswith(f"{extract_dir_name}/") for n in names) if names else False
        dest_root = parent_dir if prefixed else extract_target
        zf.extractall(dest_root)


def choose_mode_interactive() -> str:
    print("\nChoose what to install:")
    print("  1) Recommended  - Custom nodes + Core models + Face Refine + ReCaVSR 4K + Workflow")
    print("  2) Core only    - Custom nodes + Core models (T2V/I2V/R2V + 3D Latent Upscale) + Workflow")
    print("  3) Full         - Recommended + optional Singularity V2 LoRA")
    print("  4) Nodes only   - Custom nodes + Workflow ONLY (skip models; download models yourself)")
    choice = input("Enter 1, 2, 3, or 4 [default 1]: ").strip() or "1"
    return {"1": "recommended", "2": "core", "3": "full", "4": "nodes-only"}.get(choice, "recommended")


def resolve_comfyui_interactive(candidates: list[Path]) -> Path:
    if len(candidates) == 1:
        print(f"Detected ComfyUI at: {candidates[0]}")
        ans = input("Use this folder? [Y/n]: ").strip().lower()
        if ans in ("", "y", "yes"):
            return candidates[0]
    elif len(candidates) > 1:
        print("Detected multiple ComfyUI installations:")
        for idx, c in enumerate(candidates, 1):
            print(f"  {idx}) {c}")
        sel = input("Pick a number (or paste a custom path): ").strip()
        if sel.isdigit() and 1 <= int(sel) <= len(candidates):
            return candidates[int(sel) - 1]
        if sel and is_comfyui_dir(Path(sel)):
            return Path(sel)

    while True:
        raw = input("Enter the full path to your ComfyUI folder (the folder containing main.py): ").strip().strip("\"'")
        p = Path(raw)
        if is_comfyui_dir(p):
            return p
        print("Could not find main.py and comfy/ in that folder. Try again.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Install MiniMax H3 Realistic ComfyUI workflow.")
    parser.add_argument("--comfyui-path", type=Path, help="Path to ComfyUI directory (contains main.py)")
    parser.add_argument(
        "--mode",
        choices=["nodes-only", "core", "recommended", "full"],
        help="Install mode: nodes-only, core, recommended, or full",
    )
    parser.add_argument("--dry-run", action="store_true", help="Show hardware, existing files, and missing downloads without changing anything")
    parser.add_argument("--update-nodes", action="store_true", help="Run git pull on already-installed git custom nodes")
    parser.add_argument("--skip-pip", action="store_true", help="Skip pip install for custom node requirements")
    parser.add_argument("--yes", "-y", action="store_true", help="Non-interactive mode (accept detected ComfyUI path and defaults)")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    print(f"=== {manifest['name']} Installer ===")

    if args.comfyui_path:
        comfy_dir = args.comfyui_path.expanduser().resolve()
        if not is_comfyui_dir(comfy_dir):
            print(f"[ERROR] {comfy_dir} does not look like a ComfyUI folder (missing main.py or comfy/).")
            return 1
    else:
        candidates = discover_comfyui_paths()
        if args.yes:
            if not candidates:
                print("[ERROR] Could not auto-detect ComfyUI. Pass --comfyui-path <PATH>.")
                return 1
            comfy_dir = candidates[0]
            print(f"Auto-detected ComfyUI: {comfy_dir}")
        else:
            comfy_dir = resolve_comfyui_interactive(candidates)

    mode = args.mode or ("recommended" if args.yes else choose_mode_interactive())
    active_tiers = MODE_TIERS[mode]

    py_exe = detect_comfy_python(comfy_dir)
    custom_nodes_dir = comfy_dir / "custom_nodes"
    model_roots = collect_model_roots(comfy_dir)
    primary_models_dir = comfy_dir / "models"

    print()
    inspect_hardware(comfy_dir)
    print(f"ComfyUI Dir : {comfy_dir}")
    print(f"Python Exe  : {py_exe}")
    print(f"Model Roots : {', '.join(str(r) for r in model_roots)}")
    print(f"Install Mode: {mode}\n")

    git_nodes = manifest["git_custom_nodes"]
    bundled_nodes = manifest["bundled_custom_nodes"]

    print("--- Custom Nodes Plan ---")
    nodes_to_clone = []
    nodes_to_bundle = []
    for n in git_nodes:
        existing = find_existing_node_dir(n, custom_nodes_dir)
        if existing:
            print(f"  [SKIP] {n['name']} (already at {existing.name})")
            if args.update_nodes and (existing / ".git").is_dir() and not args.dry_run:
                run_cmd(["git", "-C", str(existing), "pull"])
        else:
            print(f"  [INSTALL] {n['name']} <- {n['url']}")
            nodes_to_clone.append(n)

    for b in bundled_nodes:
        existing = find_existing_node_dir(b, custom_nodes_dir)
        if existing:
            print(f"  [SKIP] {b['name']} (already at {existing.name})")
        else:
            print(f"  [COPY] {b['name']} <- {b['source_dir']}")
            nodes_to_bundle.append(b)

    print("\n--- Models Plan ---")
    selected_models = [m for m in manifest["models"] if m["tier"] in active_tiers]
    models_to_download = []
    total_download_bytes = 0

    if not selected_models:
        print("  [NODES-ONLY MODE] Skipping model downloads; you can place models manually.")
    else:
        for m in selected_models:
            existing = find_existing_model(m, model_roots)
            if existing:
                print(f"  [SKIP - ALREADY INSTALLED] {m['filename']} ({existing})")
            else:
                size_str = fmt_bytes(m["size_bytes"]) if m.get("size_bytes") else "unknown size"
                print(f"  [DOWNLOAD] {m['filename']} ({size_str}) -> models/{m['target_subdir']}/")
                models_to_download.append(m)
                total_download_bytes += int(m.get("size_bytes") or 0)

        if models_to_download:
            print(f"\nEstimated download size for missing models: {fmt_bytes(total_download_bytes)}")

    wf_src = REPO_ROOT / manifest["workflow_file"]
    wf_dest_dir = comfy_dir / "user" / "default" / "workflows"
    wf_dest = wf_dest_dir / wf_src.name
    print("\n--- Workflow File ---")
    print(f"  {'[OVERWRITE]' if wf_dest.is_file() else '[COPY]'} {wf_dest}")

    if args.dry_run:
        print("\n[DRY RUN] No changes made.")
        return 0

    if not args.yes and (nodes_to_clone or nodes_to_bundle or models_to_download):
        go = input("\nProceed with installation? [Y/n]: ").strip().lower()
        if go not in ("", "y", "yes"):
            print("Cancelled.")
            return 0

    custom_nodes_dir.mkdir(parents=True, exist_ok=True)
    has_git = shutil.which("git") is not None
    for n in nodes_to_clone:
        target = custom_nodes_dir / n["folder"]
        ok = False
        if has_git:
            rc = run_cmd(["git", "clone", "--depth", "1", n["url"], str(target)])
            ok = rc == 0
        if not ok:
            ok = install_repo_via_zip(n["url"], target)
        if ok and not args.skip_pip:
            install_requirements(target, py_exe)
        elif not ok:
            print(f"  [WARN] Could not install {n['name']} automatically; install it manually from {n['url']}")

    for b in bundled_nodes:
        src = REPO_ROOT / b["source_dir"]
        target = custom_nodes_dir / b["folder"]
        shutil.copytree(src, target, dirs_exist_ok=True)
        print(f"  Copied {b['name']} -> {target}")
        if not args.skip_pip:
            install_requirements(target, py_exe, b.get("pip_packages"))

    failed_models = []
    for m in models_to_download:
        dest = primary_models_dir / m["target_subdir"] / m["filename"]
        print(f"\nDownloading {m['filename']}...")
        ok = download_file(m["url"], dest, m.get("size_bytes"))
        if not ok:
            failed_models.append(m)
            continue
        if m.get("extract_dir"):
            print(f"  Extracting {dest.name} -> {dest.parent / m['extract_dir']}...")
            extract_zip_smart(dest, dest.parent, m["extract_dir"])

    wf_dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(wf_src, wf_dest)
    print(f"\nWorkflow copied to: {wf_dest}")

    if failed_models:
        print("\n[WARNING] Some files failed to download automatically:")
        for m in failed_models:
            link = m.get("mirror_page") or m["url"]
            print(f"  - {m['filename']} -> download manually from {link} into {primary_models_dir / m['target_subdir']}")
        print("Restart ComfyUI once done.")
        return 2

    print("\nAll done! Restart ComfyUI and load MiniMax_H3_Realistic_Workflow.json from Workflows.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
