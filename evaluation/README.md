# Evaluating saved examples

Run these commands in the repository root. Evaluation reads the PNGs and labels directly. It does not call a ranking service or regenerate any images.

## First run

```bash
python -m pip install -r requirements.txt
python -m EverywherePP verify
python -m EverywherePP evaluate --list-models
python -m EverywherePP evaluate --images "output/CFM+everywhere++_Res-50" --models densenet121 --limit 1 --device cpu
python -m EverywherePP evaluate --images "output/CFM+everywhere++_Res-50" --group cnn --report reports/cfm_pp_cnn.json
```

The first test uses one image from the beginning of the CSV. Omit `--limit` to evaluate all 1,000. The full run checks for missing or extra PNGs. Choose a new report filename for each run. On the archived CFM + everywhere++ set, the CPU reference is 858/1000 for DenseNet121, 905/1000 for ConvNeXt-Tiny and 611/1000 for MobileNetV2. The mean is 79.1%.

## Targets

| Group | Default targets | Implementation |
| --- | --- | --- |
| `cnn` | DenseNet121, ConvNeXt-Tiny, MobileNetV2 | [Classifiers](classifiers.py) |
| `transformer` | Swin-T, CaiT-S24, CrossViT-15 | [Classifiers](classifiers.py) |
| `clip` | CLIP RN50, SigLIP, OpenCLIP ViT-H/14 | [Image and text encoders](clip.py) |
| `mllm` | Qwen3.5-9B, InternVL3-8B, BLIP-2 Flan-T5-XL | [Caption generation](mllm.py) and [target matching](caption_match.py) |
| `defense` | Inc-v3-ens3, Inc-v3-ens4, IncRes-v2-ens | [Defense networks](defense/) |

Use `--group all` for these 15 targets or `--models` followed by individual IDs from [the full registry](assets/groups.json). The registry also includes other classifiers and hybrid models. Each model runs separately. `--device` defaults to CUDA when available. Use `--batch 1` for a small memory footprint.

## Weights

The release contains model definitions and [checkpoint hashes and preprocessing](assets/models.json). Model weights are external. Torchvision, timm and OpenCLIP can fetch library weights for their supported models. Library versions and weights can change. For the exact experiment checkpoints, copy [weights.example.json](weights.example.json) to `weights.local.json` in the repository root. Keep the entries you need and point them to your own checkpoints. Relative paths are resolved from the JSON file. The program checks local files against the experiment hashes before loading. A repackaged file can have a different hash even if its parameters are the same.

For the CLIP and MLLM groups, also run

```bash
python -m pip install -r evaluation/requirements.txt
python -m nltk.downloader wordnet
```

SigLIP and the caption models require complete local model directories, including tokenizer, processor and configuration files. Use the directories corresponding to the entries in [the checkpoint manifest](assets/models.json). Use BF16-capable hardware for the caption models. An example configuration covering CLIP and the three default caption models is shown below. The other two CLIP encoders use their library weights when omitted.

```json
{
  "siglip": "weights/siglip",
  "qwen3_5_9b": "weights/qwen3_5_9b",
  "internvl3_8b": "weights/internvl3_8b",
  "blip2_flan_t5_xl": "weights/blip2_flan_t5_xl"
}
```

For the three defense models, use the original [converted weights](https://github.com/ylhz/tf_to_pytorch_model/releases/tag/v1.0) and the last three entries in [weights.example.json](weights.example.json). Each URL and SHA-256 is recorded in [models.json](assets/models.json). The included network definitions come from [the archived implementation](https://github.com/ylhz/tf_to_pytorch_model/tree/3f4920ade1682e20e6f603dab27a8df5819bb0ee). The loader checks both the network file and the checkpoint before opening the NumPy archive. It removes the background logit and retains the 1,000 ImageNet classes.

```bash
python -m EverywherePP evaluate --images "output/CFM+everywhere++_Res-50" --group transformer --report reports/cfm_pp_transformer.json
python -m EverywherePP evaluate --images "output/CFM+everywhere++_Res-50" --group clip --weights weights.local.json --report reports/cfm_pp_clip.json
python -m EverywherePP evaluate --images "output/CFM+everywhere++_Res-50" --group mllm --weights weights.local.json --batch 1 --report reports/cfm_pp_mllm.json
python -m EverywherePP evaluate --images "output/CFM+everywhere++_Res-50" --group defense --weights weights.local.json --report reports/cfm_pp_defense.json
```

## Scoring

[The evaluator](run.py) compares the predicted class to the per-image target. It uses all evaluated images as the denominator and reports clean predictions separately. The CLIP models use a single text prompt for each ImageNet class. For caption models, success requires an unambiguous, affirmative reference to the target in the generated caption. The report preserves the caption, the matching aliases and review flags. This metric differs from classifier top-1 ASR.

Each model's ASR is rounded to one decimal before computing the group mean. The mean is rounded to one decimal using half-up rounding. ResNet-50 is the surrogate and is excluded from the black-box average. If you select only a subset, the average covers those targets only.

The JSON report records per-image predictions, successful counts, sample scope, completed models and device. `inference_seconds` covers adversarial inputs including preprocessing. `elapsed_seconds` also includes loading and clean inference. Peak allocated GPU memory is reported in GiB and is null on CPU. A partial report has `complete: false`. Check both `complete` and `scope` before using a result.

## Tested environment

All 15 default targets completed a one-image test on a second machine using CPU inference and the archived checkpoints. The local full-panel test above covered the three CNNs. The cross-machine tests used PyTorch 2.11.0, torchvision 0.26.0, Transformers 5.20.2, OpenCLIP 3.3.0, accelerate 1.15.0, sentencepiece 0.2.1 and NLTK 3.10.4.

Transformers warned about SigLIP's configured special-token IDs and retained separate input and output weights for BLIP-2 and InternVL3. Qwen used the slower PyTorch implementation when optional kernels were unavailable. No checkpoint was edited.
