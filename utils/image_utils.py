from diffusers.image_processor import VaeImageProcessor


def decode_vq_to_image(vq_codes, vqvae):
    scale = 2 ** (len(vqvae.config.block_out_channels) - 1)
    height, width = 512 // scale, 512 // scale
    latents = (vq_codes.view(1, height, width) - 126356).long()
    reconstruction = vqvae.decode(
        latents,
        force_not_quantize=True,
        shape=(1, height, width, vqvae.config.latent_channels),
    ).sample.clip(0, 1)
    processor = VaeImageProcessor(vae_scale_factor=scale, do_normalize=False)
    return processor.postprocess(reconstruction.detach(), output_type="pil")[0]


def calculate_vq_params(image_height: int, image_width: int, vae_scale: int = 16):
    token_grid_height = image_height // vae_scale
    token_grid_width = image_width // vae_scale
    seq_len = token_grid_height * token_grid_width
    newline_every = token_grid_width
    return seq_len, newline_every, token_grid_height, token_grid_width


def add_break_line(sequence: list, H: int, W: int, new_number: int = 0) -> list:
    result = []
    for i in range(H):
        start = i * W
        end = start + W
        row = sequence[start:end]
        result.extend(row + [new_number])
    return result
