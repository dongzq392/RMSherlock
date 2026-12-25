# RMSherlock
RMSherlock is a genome foundation model-based framework for RNA modification prediction across species and biological conditions, with an integrated natural-language agent for interactive analysis and downstream applications.
## Overview
We propose RMSherlock, a genome foundation model-based framework for RNA modification prediction across species and biological conditions. By integrating sequence features, species-specific preferences, and dynamic biological contexts, RMSherlock achieves zero-shot cross-species generalization and condition-specific RNA modification prediction. Powered by the **Evo foundation model** and **LoRA fine-tuning**, it provides high-resolution modification landscape predictions. Moreover, RMSherlock features an integrated natural-language Agent for interactive analysis and unlocks powerful downstream applications, ranging from RNA structural correlation to codon optimization for mRNA therapeutics.
![overview](https://github.com/dongzq392/RMSherlock/blob/main/img/overview.png)
## Installation
RMSherlock works with Python 3.12. Based on empirical testing, the libraries with strict version requirements are peft and transformers, and their corresponding versions are as follows:
```
pip install peft==0.18.1 transformers==4.55.2
```
This project relies on **flash-attn**, but the default PyPI version may fail to compile for newer PyTorch versions. We provide a pre-compiled wheel for PyTorch 2.8 + CUDA 12.8 + Python 3.12.
Download flash_attn-2.7.4+cu128torch2.8-cp312-cp312-linux_x86_64.whl from this repository and install it:
```
pip install ./flash_attn-2.7.4+cu128torch2.8-cp312-cp312-linux_x86_64.whl
```
##  Model Weights Preparation
Our code relies on the pretrained evo-1-131k-base model. When you run Evo('evo-1-131k-base'), the evo library will automatically download the model from Hugging Face and cache it in ~/.cache/huggingface/hub/.
### ⚠️ Important for Network Issues:
If you are located in a region with slow access to Hugging Face, the automatic download might fail (e.g., HTTP 429 Too Many Requests or Timeout). We highly recommend downloading the model manually first:
### Option A (Recommended): Download via Hugging Face CLI
```
hf download togethercomputer/evo-1-131k-base --local-dir ./evo-1-131k-base
```
### Option B: Use local absolute path
After downloading, you can modify the model loading path in our code to point to your local directory:
```
# Change this in the code
evo_model = Evo('evo-1-131k-base') 
# To this:
evo_model = Evo('/your/path/to/evo-1-131k-base')
```
## Downstream tasks
Here are the links to the downstream tasks and tutorials mentioned in our article.
  | Downstream task           | Link                                                                                                                                           |
  |:-------------------------- |:--------------------------|
  | Compare experimentally validated HCV m6A regions with predicted modification profiles  | [HCV_m6A.ipynb](https://github.com/dongzq392/RMSherlock/blob/main/downstream_tasks/HCV_m6A.ipynb)                |
  | RNA modification–RBP co-localization          | [RNA_modification_RBP_colocalization.ipynb](https://github.com/dongzq392/RMSherlock/blob/main/downstream_tasks/RNA_modification_RBP_colocalization.ipynb)                 |
  | RNA modification–structure association             | [RNA_modification_structure_association.ipynb](https://github.com/dongzq392/RMSherlock/blob/main/downstream_tasks/RNA_modification_structure_association.ipynb)                       |
  | SARS-Cov-2 spike codon optimization | [Spike_codon_optimization.ipynb](https://github.com/dongzq392/RMSherlock/blob/main/downstream_tasks/Spike_codon_optimization.ipynb) |
  | TP53 codon optimization     | [TP53_codon_optimization.ipynb](https://github.com/dongzq392/RMSherlock/blob/main/downstream_tasks/TP53_codon_optimization.ipynb)         |
  | Evolutionary conservation of m6A  | [evolutionary_conservation.ipynb](https://github.com/dongzq392/RMSherlock/blob/main/downstream_tasks/evolutionary_conservation.ipynb)               |

## RMSherlock-Agent

## Contributing

We greatly welcome contributions to RMSherlock. Please submit a pull request if you have any ideas or bug fixes. We also
welcome any issues you encounter while using RMSherlock.
