"""MCP adapter that invokes the repository's native HY-Motion CLI."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("hy-motion-1.0")
PACKAGE_ROOT = Path(__file__).resolve().parents[4]
REPO_ROOT = Path(os.getenv("HY_MOTION_REPO_ROOT", str(PACKAGE_ROOT))).expanduser().resolve()
MODEL_PYTHON = os.getenv("HY_MOTION_PYTHON", sys.executable)
OUTPUT_ROOT = Path(os.getenv("HY_MOTION_OUTPUT_DIR", str(REPO_ROOT / "output" / "mcp"))).expanduser().resolve()
GENERATION_TIMEOUT = int(os.getenv("HY_MOTION_GENERATION_TIMEOUT_SECONDS", "3600"))


def _model_path(variant: str) -> Path:
    configured = os.getenv("HY_MOTION_MODEL_PATH")
    if configured:
        return Path(configured).expanduser().resolve()
    folder = "HY-Motion-1.0" if variant == "standard" else "HY-Motion-1.0-Lite"
    return (REPO_ROOT / "ckpts" / "tencent" / folder).resolve()


def _safe_output_dir(subdir: str) -> Path:
    value = (subdir or "default").strip()
    if len(value) > 64 or not re.fullmatch(r"[A-Za-z0-9_-]+", value) or value in {".", ".."}:
        raise ValueError("output_subdir may contain only letters, numbers, underscore and hyphen (max 64)")
    root = OUTPUT_ROOT.resolve()
    target = (root / value).resolve()
    if target == root or root not in target.parents:
        raise ValueError("Invalid output directory")
    target.mkdir(parents=True, exist_ok=True)
    return target


def _validate_prompt(prompt: str) -> str:
    if not isinstance(prompt, str):
        raise ValueError("prompt must be text")
    prompt = " ".join(prompt.replace("#", " ").split())
    if not prompt:
        raise ValueError("prompt cannot be empty")
    if len(prompt.split()) > 60:
        raise ValueError("HY-Motion recommends prompts under 60 words")
    return prompt


def _runtime_probe() -> dict[str, Any]:
    code = (
        "import json, importlib.util; "
        "import torch; "
        "g=[] if not torch.cuda.is_available() else "
        "[{'name':torch.cuda.get_device_name(i),"
        "'vram_gb':round(torch.cuda.get_device_properties(i).total_memory/1024**3,1)} "
        "for i in range(torch.cuda.device_count())]; "
        "print(json.dumps({'torch':torch.__version__,'cuda_available':torch.cuda.is_available(),"
        "'gpus':g,'fbx_sdk':importlib.util.find_spec('fbx') is not None}))"
    )
    try:
        p = subprocess.run([MODEL_PYTHON, "-c", code], cwd=str(REPO_ROOT),
                           capture_output=True, text=True, timeout=30, check=False)
        if p.returncode != 0:
            return {"available": False, "error": (p.stderr or p.stdout)[-3000:]}
        data = json.loads(p.stdout.strip().splitlines()[-1])
        data["available"] = True
        return data
    except Exception as exc:
        return {"available": False, "error": str(exc)}


@mcp.tool()
def hy_motion_status(model_variant: str = "lite") -> dict[str, Any]:
    """Check repository, model checkpoint, Python runtime, CUDA GPUs and FBX export support."""
    if model_variant not in {"lite", "standard"}:
        raise ValueError("model_variant must be lite or standard")
    model = _model_path(model_variant)
    cfg, ckpt = model / "config.yml", model / "latest.ckpt"
    probe = _runtime_probe()
    repo_ok = (REPO_ROOT / "local_infer.py").is_file()
    ready = repo_ok and cfg.is_file() and ckpt.is_file() and probe.get("available", False)
    gpus = probe.get("gpus", [])
    minimum = 24 if model_variant == "lite" else 26
    sufficient_gpu = any(g.get("vram_gb", 0) >= minimum for g in gpus)
    return {
        "ready": ready,
        "repository_root": str(REPO_ROOT),
        "model_variant": model_variant,
        "model_path": str(model),
        "config_found": cfg.is_file(),
        "checkpoint_found": ckpt.is_file(),
        "runtime": probe,
        "recommended_min_vram_gb": minimum,
        "gpu_memory_sufficient": sufficient_gpu,
        "generation_note": (
            "GPU VRAM meets the repository's published recommendation."
            if sufficient_gpu else
            "No GPU meeting the published VRAM recommendation was detected; generation may fail or exhaust memory."
        ),
    }


@mcp.tool()
def generate_human_motion(
    prompt: str,
    duration_seconds: float = 3.0,
    model_variant: str = "lite",
    cfg_scale: float = 5.0,
    num_samples: int = 1,
    output_subdir: str = "default",
) -> dict[str, Any]:
    """Generate one-person humanoid 3D motion from an English action prompt.

    Output is saved as FBX when the FBX SDK is installed; NPZ motion data and metadata
    are also written by the upstream inference pipeline. This model does not generate
    animals, non-humanoid characters, multiple people, environments or camera motion.
    """
    prompt = _validate_prompt(prompt)
    if model_variant not in {"lite", "standard"}:
        raise ValueError("model_variant must be lite or standard")
    if not 1.0 <= float(duration_seconds) <= 5.0:
        raise ValueError("duration_seconds must be between 1 and 5 for this integration")
    if not 1.0 <= float(cfg_scale) <= 10.0:
        raise ValueError("cfg_scale must be between 1 and 10")
    if not 1 <= int(num_samples) <= 4:
        raise ValueError("num_samples must be between 1 and 4")

    model = _model_path(model_variant)
    cfg, ckpt = model / "config.yml", model / "latest.ckpt"
    cli = REPO_ROOT / "local_infer.py"
    if not cli.is_file():
        raise FileNotFoundError(f"HY-Motion CLI not found: {cli}")
    if not cfg.is_file() or not ckpt.is_file():
        raise FileNotFoundError(
            f"Model weights are missing. Expected config.yml and latest.ckpt under {model}"
        )

    probe = _runtime_probe()
    if not probe.get("available"):
        raise RuntimeError("HY-Motion Python runtime is unavailable: " + str(probe.get("error")))
    if not probe.get("cuda_available") and os.getenv("HY_MOTION_ALLOW_CPU", "0") != "1":
        raise RuntimeError("CUDA GPU not detected. Set HY_MOTION_ALLOW_CPU=1 only if you explicitly accept CPU inference.")
    minimum = 24 if model_variant == "lite" else 26
    gpus = probe.get("gpus", [])
    if gpus and not any(g.get("vram_gb", 0) >= minimum for g in gpus):
        if os.getenv("HY_MOTION_ALLOW_LOW_VRAM", "0") != "1":
            raise RuntimeError(
                f"No GPU meets the recommended {minimum} GB VRAM for {model_variant}. "
                "Set HY_MOTION_ALLOW_LOW_VRAM=1 to attempt at your own risk."
            )

    output_base = _safe_output_dir(output_subdir)
    job_id = uuid.uuid4().hex[:12]
    output_dir = (output_base / job_id).resolve()
    if output_base.resolve() not in output_dir.parents:
        raise ValueError("Invalid job output directory")
    output_dir.mkdir(parents=True, exist_ok=False)
    frames = max(30, int(round(float(duration_seconds) * 30)))
    before = {p.resolve() for p in output_dir.rglob("*") if p.is_file()}

    with tempfile.TemporaryDirectory(prefix="hy-motion-mcp-") as temp:
        input_file = Path(temp) / "prompt.txt"
        # The upstream parser expects prompt#frame_count#numeric_id.
        input_file.write_text(f"{prompt}#{frames}#1\n", encoding="utf-8")
        command = [
            MODEL_PYTHON, str(cli),
            "--model_path", str(model),
            "--input_text_dir", temp,
            "--output_dir", str(output_dir),
            "--cfg_scale", str(float(cfg_scale)),
            "--num_seeds", str(int(num_samples)),
            "--disable_rewrite",
            "--disable_duration_est",
        ]
        try:
            completed = subprocess.run(
                command, cwd=str(REPO_ROOT), capture_output=True, text=True,
                timeout=GENERATION_TIMEOUT, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"HY-Motion exceeded {GENERATION_TIMEOUT} seconds. Check GPU load and job output directory."
            ) from exc

    generated = sorted(
        str(p.resolve()) for p in output_dir.rglob("*")
        if p.is_file() and p.resolve() not in before
    )
    if completed.returncode != 0:
        return {
            "success": False,
            "job_id": job_id,
            "return_code": completed.returncode,
            "generated_files": generated,
            "stderr_tail": (completed.stderr or "")[-5000:],
            "stdout_tail": (completed.stdout or "")[-3000:],
        }

    batch_results = []
    for path in generated:
        if Path(path).name.startswith("batch_results_") and path.endswith(".json"):
            try:
                batch_results = json.loads(Path(path).read_text(encoding="utf-8"))
            except Exception:
                pass
    return {
        "success": True,
        "job_id": job_id,
        "prompt": prompt,
        "duration_seconds": float(duration_seconds),
        "frames": frames,
        "model_variant": model_variant,
        "output_directory": str(output_dir),
        "generated_files": generated,
        "fbx_export_available": bool(probe.get("fbx_sdk")),
        "batch_results": batch_results,
        "stdout_tail": (completed.stdout or "")[-3000:],
        "stderr_tail": (completed.stderr or "")[-3000:],
        "powered_by_notice": "Powered by Tencent HY-Motion 1.0",
    }


@mcp.tool()
def list_generated_motions(output_subdir: str = "default", limit: int = 50) -> dict[str, Any]:
    """List generated FBX, NPZ, metadata and batch-result files in the configured output folder."""
    if not 1 <= int(limit) <= 200:
        raise ValueError("limit must be between 1 and 200")
    folder = _safe_output_dir(output_subdir)
    items = []
    for path in sorted(folder.rglob("*"), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True):
        if path.is_file() and path.suffix.lower() in {".fbx", ".npz", ".json", ".txt", ".html"}:
            items.append({
                "name": path.name,
                "path": str(path.resolve()),
                "size_bytes": path.stat().st_size,
                "modified": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(path.stat().st_mtime)),
            })
            if len(items) >= int(limit):
                break
    return {"output_directory": str(folder), "count": len(items), "files": items}


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
