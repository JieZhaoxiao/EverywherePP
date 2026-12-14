# everywhere++

Official Repository for Paper: **Attacking Locally and Globally with Context Preservation to Boost Targeted Transferability**

## 🚀 Environment Setup

Since our mechanisms are built upon established frameworks, please follow the original setup instructions:

- **Image Classification:** Refer to the official [TransferAttack](https://github.com/Trustworthy-AI-Group/TransferAttack) repository for dependency and dataset setup.

## 🧭 Overview

![Figure 5. Overview of the proposed everywhere++ attack](overview.png)

## 📁 Dataset

ImageNet-compatible Dataset. We have downloaded and stored the images in *./data/images*. Labels are in `./data/labels.csv`.

## 📊 Evaluate Adversarial Examples

We have provided the adversarial examples crafted using ResNet-50 as the surrogate in *./output*.

- `IDAA_Res-50`
- `IDAA+everywhere_Res-50`
- `IDAA+everywhere++_Res-50`
- `CFM_Res-50`
- `CFM+everywhere_Res-50`
- `CFM+everywhere++_Res-50`

To evaluate a bundled set of adversarial examples, run the command below with `--images` set to the corresponding directory under `output/`.

```bash
python -m EverywherePP evaluate --images "output/CFM+everywhere++_Res-50" \
  --group cnn --device cuda --batch 16 \
  --report ../everywherepp_evaluation.json
```

See the [evaluation instructions](evaluation/README.md) for dependencies, model weights and other target models.

## 🛠️ Craft Adversarial Examples

### TransferAttack (Image Classification)

The [cached rankings](EverywherePP/assets/rankings_M4.json) are included. To generate new rankings, copy `.env.example` to `.env` in the `api/` folder and fill in `API_MODEL` and `DASHSCOPE_API_KEY`. See the [system prompt](api/system_prompt.txt) and [user prompt](api/prompt.txt).

**Running an Attack Example:** Assuming you are in the repository root directory with properly configured datasets, run:

```bash
# Optional: uncomment to request new rankings from Bailian (paid API)
# python -m api.generate_rankings --output api/rankings.local.json

# CFM
python -m EverywherePP generate --method cfm --variant base

# CFM + everywhere
python -m EverywherePP generate --method cfm --variant everywhere

# CFM + everywhere++
python -m EverywherePP generate --method cfm --variant everywhere++

# IDAA + everywhere++
python -m EverywherePP generate --method idaa --variant everywhere++
```

To use newly generated rankings, add `--rankings api/rankings.local.json` to either `everywhere++` command.

## 🙏 Acknowledgements

We would like to thank the authors of the following works, which significantly facilitated our research and codebase construction.

- [TransferAttack](https://github.com/Trustworthy-AI-Group/TransferAttack)
- [Everywhere Attack](https://arxiv.org/abs/2501.00707)
- [Converted defense models](https://github.com/ylhz/tf_to_pytorch_model)
