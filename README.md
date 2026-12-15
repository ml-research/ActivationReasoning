# ActivationReasoning: Logical Reasoning in Latent Activation Spaces

[![arXiv](https://img.shields.io/badge/arXiv-2510.18184-b31b1b.svg)](https://arxiv.org/abs/2510.18184)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Rail2Country-yellow)](https://huggingface.co/datasets/AIML-TUDA/Rail2Country)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT) 

**ActivationReasoning (AR)** is a framework that embeds **logical reasoning directly into the latent activation space of large language models (LLMs)**.
It transforms continuous activations into logical propositions and applies explicit reasoning rules over them, enabling transparent, interpretable, and controllable model behavior.

 AR  proceeds in three stages: 
1. **Finding latent representations**, first latent concept representations are identified (e.g., via SAEs) and organized into a dictionary; 
2. **Activating propositions**, at inference time AR detects activating concepts and maps them to logical propositions; and 
3. **Logical reasoning**, applying logical rules over these propositions to infer higher-order structures, compose new concepts, and steer model behavior. 

![Diagram](images/main.svg)


## Funding

![German Federal Ministry for Economic Affairs and Energy and European Union NextGenerationEU funding logos](images/bmwe-nextgenerationeu-en.png)

**Funded by the European Union – NextGenerationEU**

This work was supported by the German Federal Ministry for Economic Affairs and Energy (BMWE) and the European Union – NextGenerationEU – through the project “EU-SAI: Souveräne KI für Europa” (grant no. 13IPC040G).

## 🧩 Key Features

* **Logic in Latent Space:** Apply symbolic rules over latent activations.
* **Interpretability:** Trace decisions back to individual features.
* **Compositional Reasoning:** Derive higher-level abstractions from base concepts.
* **Control:** Steer model activations directly for alignment and safety.


## 🔧 Installation
Install from source:

```bash
pip install .
```

or from PyPI (once released):

```bash
pip install activation-reasoning
```

AR is compatible with:

* [**SAELens**](https://github.com/decoderesearch/SAELens) (for Gemma-Scope)
* [**EleutherAI Sparsify**](https://github.com/EleutherAI/sparsify) (for SAE-Llama)

Please install the corresponding SAE backend before running AR.
For SAELens, install the `sae-lens` package.
For Sparsify, install from the corresponding repository.
If you want the notebook/demo environment, install extra dependencies via:

```bash
pip install -r requirements.txt
```

## 🚀 Deploying AR
The `golden_gate.ipynb` notebook (our Golden Gate Bridge walkthrough) shows the full flow end to end. The quick-start below mirrors that flow:
- Pick a backbone + SAE pair (`llama3_1`, `gemma2` examples) and point AR to the layer/hook where activations should be read.
- Define your symbolic ingredients (`rules`, `concepts`) and a cache directory to store discovered activations and reasoning artifacts.
- Instantiate `ActivationReasoning` with a `LogicConfig`; defaults favor top-k concept search/steering. See `ar/config.py` for every knob (search, detection, steering, reasoning) and use `LogicConfig.load/save` to version configs.
- Run `search()` once to index concept latent representations (uses config search/detection knobs, caches to `output/`).
- Call `detect()` to scan prompts and return detected concepts/metadata without generation.
- Use `generate()` to steer generation with active rules; pass `logic_config` to override on the fly and `return_meta_data=True` to inspect concept/rule activations.

```python
from activation_reasoning import ActivationReasoning
from activation_reasoning.logic.config import LogicConfig

llama3_1 = {
    "model_name": "meta-llama/Meta-Llama-3.1-8B",
    "sae_name": "EleutherAI/sae-llama-3.1-8b-64x",
    "layer": 23,
    "hookpoint": "layers.23",
}

gemma2 = {
    "model_name": "google/gemma-2-9b-it",
    "sae_name": "gemma-scope-9b-pt-res-canonical",
    "layer": 20,
    "hookpoint": "layer_20/width_131k/canonical",
}

al_model = ActivationReasoning(
    rules=rules,
    concepts=concepts,
    cache_dir=f"output",
    **gemma2,
    config=LogicConfig(),
    verbose=True,
    )

```

## 🧩 Example Use Cases

![Diagram](images/motivation.svg)


## 📈 Results Summary

| Task                  | Model        | w/ AR     | Gain   |
| --------------------- | ------------ | --------- | ------ |
| PrOntoQA (5-hop)      | Llama-3.1-8B | **95.3%** | +45.0% |
| Rail2Country-Meta     | Gemma-2-9B   | **86.0%** | +60.3% |
| ProverQA (Hard)       | Llama-3.1-8B | **70.8%** | +34.0% |
| BeaverTails (Overall) | Llama-3.1-8B | **83.0%** | +25.2% |

AR outperforms standard SAEs, instruction-tuned models, and even reasoning-specialized LLMs such as **DeepSeek-R1** and **GPT-4o**.




## 🔍 Citation

If you use this code or datasets, please cite:

```bibtex
@inproceedings{
helff2026activationreasoning,
title={ActivationReasoning: Logical Reasoning in Latent Activation Spaces},
author={Lukas Helff and Ruben Härle and Wolfgang Stammer and Felix Friedrich and Manuel Brack and Antonia Wüst and Hikaru Shindo and Patrick Schramowski and Kristian Kersting},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
}
```

---

## 🧩 Acknowledgements

Supported by **hessian.AI**, **DFKI**, **CERTAIN**, **Aleph Alpha Lab 1141**, and **TU Darmstadt**.
This research was partly funded by **BMBF (01IS22091)** and **DFG EXC-3057 “Reasonable AI.”**
