# Rarity-Aware Discrete Diffusion with Spatially Consistent Decoding for Photo-Realistic Image Super-Resolution

Ao Li, Yapeng Du, Yi Xin, Le Zhang, Guangtao Zhai, Ce Zhu and Xiaohong Liu, AAAI, 2027

---

DiMOO-SR restores photo-realistic images through parallel discrete diffusion with spatially consistent decoding.

<p align="center">
  <img width="900" src="figs/framework.png">
</p>

## Dependencies & Installation

- Python 3.10
- PyTorch 2.6.0
- NVIDIA GPU + CUDA

```bash
conda create -n dimoosr python=3.10 -y
conda activate dimoosr
pip install -r requirements.txt
```

## Inference

Model weights will be released soon. Place the downloaded model folder in `pretrained_models/DiMOO-SR/`.

A 128×128 example image, its caption and the corresponding 512×512 result are provided in `examples/`. Tested on an NVIDIA RTX 4090.

| Input (128×128) | DiMOO-SR (512×512) |
| :---: | :---: |
| <img src="examples/example.png" width="256"> | <img src="examples/example_sr.png" width="256"> |

```bash
CUDA_VISIBLE_DEVICES=0 bash run_inference.sh
```

The output is saved to `results/DiMOO-SR/example.png`. Inference uses five decoding steps with SCR.

For your own images, prepare a JSON file with `image` and `caption` fields, then run:

```bash
CUDA_VISIBLE_DEVICES=0 bash run_inference.sh \
  --in_json /path/to/images.json \
  --image_path /path/to/LR \
  --output_dir results/my_images
```

## Citation

If you find this code helpful, please cite our paper.

```bibtex
@inproceedings{li2027dimoosr,
  title={Rarity-Aware Discrete Diffusion with Spatially Consistent Decoding for Photo-Realistic Image Super-Resolution},
  author={Li, Ao and Du, Yapeng and Xin, Yi and Zhang, Le and Zhai, Guangtao and Zhu, Ce and Liu, Xiaohong},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

## Acknowledgements

This code is built on [Lumina-DiMOO](https://github.com/Alpha-VLLM/Lumina-DiMOO). We thank the authors for sharing their code.

For questions, please contact aoli@cqnu.edu.cn.
