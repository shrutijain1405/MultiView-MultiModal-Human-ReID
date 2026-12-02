import argparse
from collections import defaultdict
from hashlib import sha256 as new_sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import torch
from PIL import Image
from torchvision.transforms import Normalize, ToTensor


ANYTHERMAL_REVISION = "76742480d895aa78754a705e3a798e565eb9ae14"
ANYTHERMAL_DIGEST = "244cf373868e72b65a649d1f495e2162730ea5126d81a1f3f7572483b29ec689"


def sha256(path):
    digest = new_sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_digest(path, expected):
    digest = sha256(path)
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return digest


def manifest_images(path):
    base = path.resolve().parent
    manifest = json.loads(path.read_text())
    count = manifest["crops_per_tracklet"]
    if count != 5 or manifest["crop_bbox_dimension_scale"] != 1.0:
        raise ValueError("AnyThermal requires five tight crops per tracklet.")
    groups = set()
    crops = set()
    records = []
    for group in manifest["groups"]:
        group_id = group["id"]
        if group_id in groups or len(group["crops"]) != count:
            raise ValueError(f"Expected a distinct group with exactly {count} crops: {group_id}")
        groups.add(group_id)
        for crop in group["crops"]:
            crop_id = crop["id"]
            image_path = (base / crop["path"]).resolve(strict=True)
            if crop_id in crops or not image_path.is_relative_to(base):
                raise ValueError(f"Duplicate or invalid crop: {crop_id}")
            crops.add(crop_id)
            checked_digest(image_path, crop["sha256"])
            records.append((group_id, crop_id, image_path))
    if not records:
        raise ValueError("The crop manifest is empty.")
    return records


def load_anythermal(root, device):
    from transformers import Dinov2Model

    digest = checked_digest(root / "model.safetensors", ANYTHERMAL_DIGEST)
    processor = json.loads((root / "preprocessor_config.json").read_text())
    mean, std = processor["image_mean"], processor["image_std"]
    model, loading = Dinov2Model.from_pretrained(root, local_files_only=True, use_safetensors=True,
                                                 output_loading_info=True)
    if any(loading.values()):
        raise ValueError(f"Unexpected AnyThermal state: {loading}")
    model.requires_grad_(False).eval().to(device)
    patch = model.config.patch_size
    long_edge = 224
    normalize = Normalize(mean, std)
    to_tensor = ToTensor()

    def preprocess(image):
        ratio = long_edge / max(image.size)
        width, height = (max(patch, round(dimension * ratio / patch) * patch) for dimension in image.size)
        image = image.resize((width, height), resample=Image.Resampling.BILINEAR)
        return normalize(to_tensor(image))

    def forward(inputs):
        return model(pixel_values=inputs).last_hidden_state[:, 0, :]

    return preprocess, forward, {
        "checkpoint": "theairlabcmu/AnyThermal",
        "revision": ANYTHERMAL_REVISION,
        "checkpoint_sha256": digest,
        "feature": "Final normalized transformer layer CLS token",
        "preprocessing": {"long_edge_px": long_edge, "patch_size_px": patch, "image_mean": mean,
                          "image_std": std, "resize": "bilinear, aspect ratio to nearest patch",
                          "input_channels": "grayscale replicated to RGB"},
    }


def run(args):
    started = time.perf_counter()
    records = manifest_images(args.manifest)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    preprocess, forward, metadata = load_anythermal(args.anythermal.resolve(strict=True), device)
    by_shape = defaultdict(list)
    for index, (_, _, path) in enumerate(records):
        with Image.open(path) as image:
            grayscale = image.convert("L")
            pixels = preprocess(grayscale.convert("RGB"))
        by_shape[tuple(pixels.shape)].append((index, pixels))

    crops = [None] * len(records)
    with torch.inference_mode():
        for rows in by_shape.values():
            for start in range(0, len(rows), args.batch_size):
                batch = rows[start:start + args.batch_size]
                inputs = torch.stack([tensor for _, tensor in batch]).to(device)
                features = forward(inputs).float()
                if tuple(features.shape) != (len(batch), 768):
                    raise ValueError(f"Unexpected feature shape: {tuple(features.shape)}")
                norms = torch.linalg.vector_norm(features, dim=1, keepdim=True)
                if not torch.isfinite(features).all().item() or torch.any(norms <= 0).item():
                    raise ValueError("Nonfinite or zero-length feature returned by the encoder.")
                normalized = (features / norms).cpu().tolist()
                for (index, _), embedding in zip(batch, normalized, strict=True):
                    group_id, crop_id, _ = records[index]
                    crops[index] = {"group_id": group_id, "crop_id": crop_id, "embedding": embedding}

    output = {"encoder": "anythermal", **metadata, "manifest_sha256": sha256(args.manifest),
              "device": str(device), "torch_version": torch.__version__, "embedding_dimensions": 768,
              "seconds": round(time.perf_counter() - started, 3), "crops": crops}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as stream:
        staged = Path(stream.name)
        json.dump(output, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    staged.replace(args.output)
    print(f"AnyThermal: {len(crops)} crop embeddings in {output['seconds']} s → {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--anythermal", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if min(args.threads, args.batch_size) < 1:
        parser.error("Thread count and batch size must be positive.")
    run(args)


if __name__ == "__main__":
    main()
