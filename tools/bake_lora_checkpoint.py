"""Bake an SDXL LoRA stack into a checkpoint with the exact weights Nexfocus streams.

The streaming and assembly SDXL routes merge LoRAs on the CPU before
streaming: UNet loaded as fp16, CLIP as fp32, patches added in LoRA slot order,
then ``CpuArtifactCompiler`` materializes each key single-threaded with
key-seeded rounding. That merge is deterministic, so this tool repeats it with
the same engine functions and writes the result to a new .safetensors file.

Every tensor the LoRAs did not change is copied byte-for-byte from the source
checkpoint (VAE included). Changed tensors are written at the precision the
runtime holds them (UNet fp16, CLIP fp32). After writing, the output is
reloaded through the engine loaders and compared tensor-by-tensor with the
merged weights; any mismatch fails the run.

Run from the repository root with the engine venv:

    venv\\Scripts\\python tools\\bake_lora_checkpoint.py ^
        --checkpoint sdxl\\illustrious\\dutch_v30.safetensors ^
        --lora SDXL\\illustrious\\stabilizer_v1.safetensors 0.8 ^
        --lora SDXL\\base\\detailed_notrigger.safetensors 0.5

List LoRAs in the same order as the Nexfocus LoRA slots. ``--lora PATH W``
uses W for UNet and CLIP; ``--lora PATH W_UNET W_CLIP`` sets them separately.
Relative paths resolve against config.txt ``path_checkpoints``/``path_loras``.
Run it on the machine that produced the look: CPU kernels may round
differently on another machine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

_TORCH_TO_ST = {
    "torch.float16": "F16",
    "torch.bfloat16": "BF16",
    "torch.float32": "F32",
    "torch.float64": "F64",
    "torch.int64": "I64",
    "torch.int32": "I32",
    "torch.int16": "I16",
    "torch.int8": "I8",
    "torch.uint8": "U8",
    "torch.bool": "BOOL",
}

# Same open_clip -> transformers renames as loader._stream_load_sdxl_clip_g_into_encoder.
_CLIP_G_RENAMES = (
    ("transformer.resblocks.", "encoder.layers."),
    ("ln_1.", "layer_norm1."),
    ("ln_2.", "layer_norm2."),
    ("mlp.c_fc.", "mlp.fc1."),
    ("mlp.c_proj.", "mlp.fc2."),
    ("attn.out_proj.", "self_attn.out_proj."),
    ("token_embedding.weight", "embeddings.token_embedding.weight"),
    ("positional_embedding", "embeddings.position_embedding.weight"),
    ("ln_final.", "final_layer_norm."),
    ("text_model.", ""),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Source SDXL checkpoint (.safetensors).")
    parser.add_argument(
        "--lora",
        nargs="+",
        action="append",
        default=[],
        metavar="ARG",
        help="PATH WEIGHT [CLIP_WEIGHT]; repeat in LoRA slot order.",
    )
    parser.add_argument("--output", help="Output .safetensors (default: next to the checkpoint, '_baked' suffix).")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output file.")
    parser.add_argument("--skip-verify", action="store_true", help="Skip the reload-and-compare check.")
    return parser.parse_args()


def _config_paths() -> dict:
    config_path = REPO_ROOT / "config.txt"
    if not config_path.exists():
        return {}
    try:
        return json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _resolve(path_text: str, config_key: str) -> Path:
    path = Path(path_text)
    if path.exists():
        return path.resolve()
    roots = _config_paths().get(config_key) or []
    for root in [roots] if isinstance(roots, str) else roots:
        candidate = Path(root) / path_text
        if candidate.exists():
            return candidate.resolve()
    raise SystemExit(f"File not found: {path_text} (also tried config.txt {config_key})")


def _parse_lora_specs(raw_specs: list[list[str]]) -> list[tuple[Path, float, float]]:
    specs = []
    for raw in raw_specs:
        if len(raw) not in (2, 3):
            raise SystemExit(f"--lora takes PATH WEIGHT [CLIP_WEIGHT], got: {' '.join(raw)}")
        path = _resolve(raw[0], "path_loras")
        unet_weight = float(raw[1])
        clip_weight = float(raw[2]) if len(raw) == 3 else unet_weight
        specs.append((path, unet_weight, clip_weight))
    return specs


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_len))
    return header, 8 + header_len


def _tensor_bytes(tensor) -> memoryview:
    flat = tensor.detach().contiguous().reshape(-1)
    import torch

    return memoryview(flat.view(torch.uint8).numpy())


def _load_merged_unet(ckpt: str, specs, loader, backend_lora, sdxl_def, CpuArtifactCompiler, SafeOpenHeaderOnly):
    import torch

    cpu = torch.device("cpu")
    unet = loader._stream_load_sdxl_unet_from_checkpoint(
        ckpt,
        load_device=cpu,
        offload_device=cpu,
        dtype=torch.float16,
        reload_source=ckpt,
        reload_prefixes=sdxl_def.PREFIXES["unet"],
        raw_byte_stream=True,
    )
    key_map = backend_lora.model_lora_keys_unet(unet.model)
    patch_count = 0
    for path, unet_weight, _clip_weight in specs:
        if unet_weight == 0.0:
            continue
        patch_dict = backend_lora.load_lora(SafeOpenHeaderOnly(str(path)), key_map, log_missing=False)
        if patch_dict:
            unet.add_patches(patch_dict, unet_weight)
            patch_count += len(patch_dict)
    CpuArtifactCompiler.compile_streaming_unet_patcher(unet, pin_unet_host=False)
    return unet, patch_count


def _load_merged_clip(ckpt: str, specs, loader, backend_lora, sdxl_def, CpuArtifactCompiler, SafeOpenHeaderOnly):
    import torch

    cpu = torch.device("cpu")
    clip = loader.load_sdxl_clip(
        ckpt,
        ckpt,
        load_device=cpu,
        offload_device=cpu,
        dtype=torch.float32,
        reload_source_l=ckpt,
        reload_source_g=ckpt,
        reload_prefixes_l=sdxl_def.PREFIXES["clip_l"],
        reload_prefixes_g=sdxl_def.PREFIXES["clip_g"],
    )
    key_map = backend_lora.model_lora_keys_clip(clip.patcher.model)
    patch_count = 0
    for path, _unet_weight, clip_weight in specs:
        if clip_weight == 0.0:
            continue
        patch_dict = backend_lora.load_lora(SafeOpenHeaderOnly(str(path)), key_map, log_missing=False)
        if patch_dict:
            clip.patcher.add_patches(patch_dict, clip_weight)
            patch_count += len(patch_dict)
    if patch_count:
        CpuArtifactCompiler.compile_patcher(clip.patcher)
    return clip, patch_count


def _build_candidates(ckpt: str, unet, clip, loader, sdxl_def, safe_open) -> dict:
    """Map each source checkpoint key to the merged tensor the loaders would have filled from it."""
    import torch

    candidates = {}
    unet_sd = unet.model.diffusion_model.state_dict()
    clip_l_sd = clip.patcher.model.clip_l.transformer.state_dict()
    clip_g = clip.patcher.model.clip_g
    clip_g_sd = clip_g.transformer.state_dict()

    with safe_open(ckpt, framework="pt", device="cpu") as handle:
        for raw_key, stripped in loader._collect_safetensors_matches(handle, sdxl_def.PREFIXES["unet"]):
            if stripped in unet_sd:
                candidates[raw_key] = unet_sd[stripped]

        for raw_key, normalized in loader._collect_safetensors_matches(handle, sdxl_def.PREFIXES["clip_l"]):
            target = normalized.replace("text_model.", "")
            if target in clip_l_sd:
                candidates[raw_key] = clip_l_sd[target]

        for raw_key, normalized in loader._collect_safetensors_matches(handle, sdxl_def.PREFIXES["clip_g"]):
            target = normalized
            for old, new in _CLIP_G_RENAMES:
                target = target.replace(old, new)
            if "attn.in_proj_weight" in target or "attn.in_proj_bias" in target:
                suffix = "weight" if target.endswith("in_proj_weight") else "bias"
                base = target.replace(f"attn.in_proj_{suffix}", "self_attn.")
                parts = [clip_g_sd.get(f"{base}{name}_proj.{suffix}") for name in ("q", "k", "v")]
                if all(part is not None for part in parts):
                    candidates[raw_key] = torch.cat(parts, dim=0)
            elif target == "text_projection" and getattr(clip_g, "text_projection", None) is not None:
                candidates[raw_key] = clip_g.text_projection.data
            elif target == "text_projection.weight" and getattr(clip_g, "text_projection", None) is not None:
                candidates[raw_key] = clip_g.text_projection.data.t()
            elif target == "logit_scale" and getattr(clip_g, "logit_scale", None) is not None:
                candidates[raw_key] = clip_g.logit_scale.data
            elif target in clip_g_sd:
                candidates[raw_key] = clip_g_sd[target]
    return candidates


def _write_baked(ckpt: Path, output: Path, candidates: dict, metadata_extra: dict, safe_open) -> dict:
    """Stream-write the output: unchanged tensors copied raw, changed ones written at runtime precision."""
    header, data_start = _read_header(ckpt)
    source_meta = dict(header.pop("__metadata__", {}) or {})
    ordered = sorted(header.items(), key=lambda item: item[1]["data_offsets"][0])

    replaced = {}
    with safe_open(str(ckpt), framework="pt", device="cpu") as handle:
        for key, _entry in ordered:
            candidate = candidates.get(key)
            if candidate is None:
                continue
            original = handle.get_tensor(key)
            if original.shape == candidate.shape and original.to(candidate.dtype).equal(candidate):
                continue
            replaced[key] = candidate.detach().contiguous()

    out_header = {}
    offset = 0
    for key, entry in ordered:
        if key in replaced:
            tensor = replaced[key]
            size = tensor.numel() * tensor.element_size()
            out_header[key] = {
                "dtype": _TORCH_TO_ST[str(tensor.dtype)],
                "shape": list(tensor.shape),
                "data_offsets": [offset, offset + size],
            }
        else:
            begin, end = entry["data_offsets"]
            size = end - begin
            out_header[key] = {"dtype": entry["dtype"], "shape": entry["shape"], "data_offsets": [offset, offset + size]}
        offset += size

    source_meta.update(metadata_extra)
    out_header["__metadata__"] = {str(k): str(v) for k, v in source_meta.items()}
    header_bytes = json.dumps(out_header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * ((8 - len(header_bytes) % 8) % 8)

    tmp_output = output.with_suffix(output.suffix + ".partial")
    with open(ckpt, "rb") as source, open(tmp_output, "wb") as sink:
        sink.write(struct.pack("<Q", len(header_bytes)))
        sink.write(header_bytes)
        for key, entry in ordered:
            if key in replaced:
                sink.write(_tensor_bytes(replaced[key]))
                continue
            begin, end = entry["data_offsets"]
            source.seek(data_start + begin)
            remaining = end - begin
            while remaining:
                block = source.read(min(remaining, 64 * 1024 * 1024))
                if not block:
                    raise IOError(f"Unexpected end of {ckpt} while copying {key}")
                sink.write(block)
                remaining -= len(block)
    os.replace(tmp_output, output)
    return replaced


def _hash_state(state: dict) -> dict:
    hashes = {}
    for key, tensor in state.items():
        if tensor is None or tensor.device.type == "meta":
            continue
        hashes[key] = (tuple(tensor.shape), str(tensor.dtype), hashlib.sha256(_tensor_bytes(tensor)).hexdigest())
    return hashes


def _compare(label: str, expected: dict, actual: dict) -> int:
    bad = [key for key in expected if actual.get(key) != expected[key]]
    bad += [key for key in actual if key not in expected]
    if bad:
        print(f"  {label}: {len(bad)} MISMATCHED tensors, e.g. {bad[:5]}")
    else:
        print(f"  {label}: all {len(expected)} tensors identical")
    return len(bad)


def main() -> int:
    args = _parse_args()
    ckpt = _resolve(args.checkpoint, "path_checkpoints")
    if ckpt.suffix.lower() != ".safetensors":
        raise SystemExit("Only .safetensors checkpoints are supported.")
    specs = _parse_lora_specs(args.lora)
    if not specs:
        raise SystemExit("Give at least one --lora.")
    output = Path(args.output).resolve() if args.output else ckpt.with_name(f"{ckpt.stem}_baked.safetensors")
    if output == ckpt:
        raise SystemExit("Output must differ from the source checkpoint.")
    if output.exists() and not args.overwrite:
        raise SystemExit(f"{output} exists; pass --overwrite to replace it.")

    # Engine modules parse sys.argv on import.
    sys.argv = [sys.argv[0]]
    sys.path.insert(0, str(REPO_ROOT))
    import gc

    import torch
    from safetensors import safe_open

    from backend import loader, lora as backend_lora
    from backend.cpu_compiler import CpuArtifactCompiler, SafeOpenHeaderOnly
    from backend.defs import sdxl as sdxl_def

    engine = (loader, backend_lora, sdxl_def, CpuArtifactCompiler, SafeOpenHeaderOnly)
    start = time.perf_counter()
    print(f"Checkpoint: {ckpt}")
    for index, (path, unet_weight, clip_weight) in enumerate(specs, 1):
        print(f"LoRA {index}:   {path.name}  UNet={unet_weight:g}  CLIP={clip_weight:g}")

    print("Merging UNet (fp16) ...")
    unet, unet_patches = _load_merged_unet(str(ckpt), specs, *engine)
    print(f"  {unet_patches} UNet LoRA patches")
    print("Merging CLIP (fp32) ...")
    clip, clip_patches = _load_merged_clip(str(ckpt), specs, *engine)
    print(f"  {clip_patches} CLIP LoRA patches")

    metadata_extra = {
        "nexfocus_bake": json.dumps(
            {
                "source_checkpoint": ckpt.name,
                "loras": [
                    {"file": path.name, "sha256": _sha256_file(path), "unet": unet_weight, "clip": clip_weight}
                    for path, unet_weight, clip_weight in specs
                ],
                "unet_patches": unet_patches,
                "clip_patches": clip_patches,
                "torch": torch.__version__,
            }
        )
    }

    print("Writing ...")
    candidates = _build_candidates(str(ckpt), unet, clip, loader, sdxl_def, safe_open)
    replaced = _write_baked(ckpt, output, candidates, metadata_extra, safe_open)
    print(f"  {len(replaced)} tensors changed by LoRAs, rest copied unchanged -> {output}")

    status = 0
    if not args.skip_verify:
        print("Verifying: reloading the output through the engine loaders ...")
        expected_unet = _hash_state(unet.model.diffusion_model.state_dict())
        expected_clip = _hash_state(clip.patcher.model.state_dict())
        del unet, clip, candidates, replaced
        gc.collect()
        reloaded_unet, _ = _load_merged_unet(str(output), [], *engine)
        bad = _compare("UNet", expected_unet, _hash_state(reloaded_unet.model.diffusion_model.state_dict()))
        del reloaded_unet
        gc.collect()
        reloaded_clip, _ = _load_merged_clip(str(output), [], *engine)
        bad += _compare("CLIP", expected_clip, _hash_state(reloaded_clip.patcher.model.state_dict()))
        del reloaded_clip
        if bad:
            print("VERIFY FAILED: the output does not reproduce the merged weights.")
            status = 1
        else:
            print("Verified: loading the output without LoRAs gives the same weights as the LoRA run.")

    print(f"Done in {time.perf_counter() - start:.0f}s")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
