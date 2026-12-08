"""DiMOO-SR inference with five-step spatial consistency ranking."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--vae_ckpt",
        default=None,
        help="Tokenizer/VQ directory; defaults to --checkpoint",
    )
    parser.add_argument("--in_json", default="examples/inference.json")
    parser.add_argument("--image_path", default="examples")
    parser.add_argument("--output_dir", default="results/DiMOO-SR")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.vae_ckpt = args.vae_ckpt or args.checkpoint

    import torch
    from PIL import Image
    from transformers import AutoTokenizer
    from diffusers import VQModel
    from diffusers.image_processor import VaeImageProcessor
    from model import LLaDAForMultiModalGeneration
    from generators.image_to_image_generator import generate_i2i_with_scr
    from utils.image_utils import (
        add_break_line,
        calculate_vq_params,
        decode_vq_to_image,
    )
    from utils.color_fix import adain_color_fix

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this inference script")
    entries = json.loads(Path(args.in_json).read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("Input JSON must contain a nonempty list")
    images = []
    for item in entries:
        path = Path(item["image"])
        if not path.is_absolute():
            path = Path(args.image_path) / path
        if not path.is_file():
            raise FileNotFoundError(path)
        if not isinstance(item.get("caption"), str) or not item["caption"].strip():
            raise ValueError(f"Missing caption for {path}")
        images.append(path)
    if len({path.stem for path in images}) != len(images):
        raise ValueError("Input filenames must have unique stems")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any((output_dir / (path.stem + ".png")).exists() for path in images):
        raise FileExistsError("Output already exists; choose a new --output_dir")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.vae_ckpt, trust_remote_code=True)
    model = (
        LLaDAForMultiModalGeneration.from_pretrained(
            args.checkpoint,
            torch_dtype=torch.bfloat16,
        )
        .to("cuda")
        .eval()
    )
    vqvae = VQModel.from_pretrained(args.vae_ckpt, subfolder="vqvae").to("cuda").eval()
    scale = 2 ** (len(vqvae.config.block_out_channels) - 1)
    processor = VaeImageProcessor(vae_scale_factor=scale, do_normalize=False)
    seq_len, newline_every, grid_h, grid_w = calculate_vq_params(512, 512, scale)
    mask, newline, offset = 126336, 126084, 126356

    with torch.inference_mode():
        for item, path in zip(entries, images):
            image = Image.open(path).convert("RGB")
            pixels = processor.preprocess(image).to("cuda")
            pixels = torch.nn.functional.interpolate(
                pixels, size=(512, 512), mode="bicubic", align_corners=False
            )
            latents = vqvae.encode(pixels).latents
            codes = (
                vqvae.quantize(latents)[2][2]
                .reshape(1, grid_h, grid_w)
                .flatten()
                .tolist()
            )
            lr_tokens = (
                [126349]
                + add_break_line(
                    [code + offset for code in codes], grid_h, grid_w, newline
                )
                + [126350]
            )
            instruction = (
                "<system>Generate an image according to the prompt and image.</system><user>"
                + item["caption"].strip()
                + "</user>"
            )
            prompt_ids = tokenizer(
                instruction, truncation=True, max_length=5120
            ).input_ids
            prefix = prompt_ids[:-1] + lr_tokens + prompt_ids[-1:]
            canvas = (
                [126354, 126349]
                + add_break_line([mask] * seq_len, grid_h, grid_w, newline)
                + [126350, 126355]
            )
            prompt = torch.tensor([prefix + canvas], device="cuda")
            generator = torch.Generator(device="cuda").manual_seed(args.seed)
            tokens = generate_i2i_with_scr(
                model,
                prompt,
                seq_len=seq_len,
                newline_every=newline_every,
                timesteps=5,
                temperature=1.0,
                code_start=len(prefix) + 2,
                generator=generator,
                lambda_scr=0.7,
                neighbor_window=5,
                tau_scr=0.5,
            )
            result = decode_vq_to_image(tokens, vqvae)
            result = adain_color_fix(target=result, source=image)
            output = output_dir / (path.stem + ".png")
            result.save(output)
            print(output)


if __name__ == "__main__":
    main()
