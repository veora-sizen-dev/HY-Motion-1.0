# HY-Motion MCP Plugin — v0.1.0

A real MCP server adapter for the HY-Motion 1.0 text-to-3D-human-motion inference code already present in this repository. It invokes the upstream CLI; it does not copy or reimplement the model.

## Implemented tools

- `hy_motion_status`: validates the repository, selected model checkpoint, runtime, CUDA devices and FBX SDK availability.
- `generate_human_motion`: runs `local_infer.py` for one English humanoid action prompt and returns generated artifact paths.
- `list_generated_motions`: lists FBX, NPZ and metadata files in the plugin output directory.

## Installation

Use a Python environment that can import the HY-Motion dependencies (PyTorch, Transformers, Diffusers, and the other packages in the repository requirements). Install the MCP adapter into that same environment:

```bash
cd integrations/hy_motion_mcp
pip install -e .
```

Set the environment variables:

```bash
HY_MOTION_REPO_ROOT=/absolute/path/to/HY-Motion-1.0
HY_MOTION_MODEL_PATH=/absolute/path/to/ckpts/tencent/HY-Motion-1.0-Lite
HY_MOTION_PYTHON=/absolute/path/to/the/hymotion/python
HY_MOTION_OUTPUT_DIR=/absolute/path/to/HY-Motion-1.0/output/mcp
HY_MOTION_GENERATION_TIMEOUT_SECONDS=3600
```

Then start the MCP server:

```bash
hy-motion-mcp
```

Register that command in the MCP host. Use absolute paths in the host configuration.

## Model and hardware requirements

The upstream model table reports approximately 24 GB VRAM minimum for HY-Motion-1.0-Lite and 26 GB for the standard model. The plugin checks the GPU and refuses low-memory execution unless the operator explicitly sets `HY_MOTION_ALLOW_LOW_VRAM=1`. CPU inference is disabled by default; it can be explicitly enabled with `HY_MOTION_ALLOW_CPU=1`, but may be impractically slow.

The plugin does not download weights automatically. Follow the repository's `ckpts/README.md` and obtain the checkpoints and text encoders from their official model sources.

## Actual output

The upstream pipeline always writes SMPL-H motion data as NPZ plus metadata. It exports FBX only when its FBX SDK integration is available. The MCP response reports the files that were actually created; it does not claim an FBX exists when the SDK is missing.

## Supported scope and limitations

HY-Motion 1.0 generates skeleton-based **single-person human motion** from English action prompts. It does not generate animals, non-humanoid creatures, multiple-person interactions, clothing/appearance, environments, camera animation, or seamless loops. Prompt engineering/duration estimation are disabled in this integration; duration is supplied directly.

This plugin generates motion data; it does not yet retarget arbitrary rigs or import generated FBX into Blender automatically. Connect a Blender MCP bridge separately for downstream scene assembly.

## License and territory

HY-Motion is governed by the Tencent HY-Motion 1.0 Community License Agreement in the repository root (`License.txt`), not an OSI open-source license. The agreement defines its Territory as worldwide except the EU, UK and South Korea; Algeria is not among those excluded regions. It includes use restrictions and distribution obligations. Its additional commercial-terms clause requires a separate Tencent license if, on the model release date (30 December 2025), the licensee's total products and services exceeded 1 million monthly active users in the preceding calendar month. Review the full agreement and obtain legal advice before commercial deployment or redistribution.

Do not bundle model weights in this plugin. When distributing Tencent HY-Motion 1.0 Works, include the full upstream agreement and the required Notice file. The plugin source does not grant rights to the model or weights.

## Verification status

- MCP adapter source added.
- Python syntax and validation tests are provided.
- Live generation is **not verified** in this repository-editing session: no HY-Motion GPU runtime or model checkpoint was executed here.
