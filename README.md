# NLP 2026 Group Project — LLM Fine-tuning

Replication study of [*How Many Data Points is a Prompt Worth?*](https://aclanthology.org/2021.naacl-main.208/) (Logan et al., NAACL 2021), comparing **head-based** and **prompt-based** fine-tuning of `RoBERTa-base` on two SuperGLUE classification tasks.

## Overview

This project investigates the sample efficiency of two common fine-tuning approaches for large language models:

| Approach | Method | When it shines |
|---|---|---|
| **Head-based** | Attaches a new linear classification head on top of the frozen or fine-tuned encoder | Large labelled datasets |
| **Prompt-based** | Reformulates the task as a masked cloze prompt; uses the pre-trained LM head + verbalizer | Low-data regimes |

The central question: *"How many labelled data points is a prompt worth?"*

## Tasks

### Task 1 — CB (CommitmentBank, NLI)

A 3-way natural language inference task from SuperGLUE. Given a premise and a hypothesis, the model predicts `entailment`, `contradiction`, or `neutral`.

- Training sizes explored: `[8, 16, 24, 32, 48, 72, 96, 152, 200]`
- Metric: F1-macro on a held-out test split
- Verbalizer: `yes` / `no` / `maybe`

**Results (CB — best F1 at each training size or lower):**

| # Examples | Head F1 | Prompt F1 |
|---|---|---|
| 8 | 0.2037 | 0.4082 |
| 16 | 0.4948 | 0.5138 |
| 24 | 0.5353 | 0.7500 |
| 32 | 0.5396 | 0.7500 |
| 48 | 0.5396 | 0.7500 |
| 72 | 0.7126 | 0.7582 |
| 96 | 0.7126 | 0.7582 |
| 152 | 0.7126 | 0.7582 |
| 200 | 0.7126 | 0.7582 |

**Task 1.4** — Prompt-based tuning *is* feasible with multi-token verbalizers. The joint probability of the label is computed via the chain rule over its constituent sub-tokens, making the approach applicable even when verbalizer words are split into multiple pieces by the tokenizer.

### Task 2 — BoolQ (Boolean QA)

A binary question-answering task. Given a passage and a yes/no question, the model predicts `True` or `False`.

- Training sizes explored: `[8, 16, 24, 32, 48, 72, 96, 152, 200, 320, 504, 704, 800, 1000, 2000]`
- Test set: first 500 examples from shuffled training split (seed=42)
- Metric: F1-macro
- Verbalizer: `yes` (True) / `no` (False)
- Prompt pattern: `{passage}. Question: {question}? Answer: [MASK],`

**Results (BoolQ — best F1 at each training size or lower):**

| # Examples | Head F1 | Prompt F1 |
|---|---|---|
| 8 | 0.3932 | 0.4736 |
| 16 | 0.5059 | 0.4736 |
| 24 | 0.5059 | 0.4736 |
| 32 | 0.5175 | 0.4736 |
| 48 | 0.5175 | 0.5023 |
| 72 | 0.5205 | 0.5088 |
| 96 | 0.5205 | 0.5088 |
| 152 | 0.5469 | 0.5088 |
| 200 | 0.5469 | 0.5257 |
| 320 | 0.5479 | 0.5257 |
| 504 | 0.5580 | 0.5650 |
| 704 | 0.6294 | 0.6493 |
| 800 | 0.6431 | 0.6493 |
| 1000 | 0.6875 | 0.6493 |
| 2000 | 0.7119 | 0.6493 |

### Task 3 — Discussion

**3.1 — Prompt-based vs. Head-based tuning:**

*Advantages of prompt-based:*
- More sample-efficient in low-data regimes, because it reuses the pre-trained LM head rather than initialising a new classifier from scratch.
- Better aligned with the MLM pre-training objective, reducing the gap between pre-training and fine-tuning.

*Disadvantages of prompt-based:*
- Requires careful manual design of patterns and verbalizers, which may not generalise across tasks or domains.
- Performance can be sensitive to the specific wording of the pattern; small changes can lead to large variance in results.

**3.2 — PEFT and ICL vs. full fine-tuning:**

*PEFT (e.g., LoRA):* Updates only a small fraction of parameters (often <1%), making it far more memory-efficient and faster to train than full fine-tuning. It avoids catastrophic forgetting and allows multiple task-specific adapters to be maintained cheaply on top of a shared backbone — crucial when the base model has billions of parameters.

*ICL (In-Context Learning):* Requires no gradient updates at all; task examples are passed directly in the prompt at inference time. This eliminates training cost entirely and is trivially adaptable to new tasks. However, it is constrained by context length and typically underperforms fine-tuning methods when sufficient labelled data is available.

## Setup

```bash
pip install transformers datasets evaluate torch
```

The notebook (`Copy_of_NLP_2026_Group_Project-3.ipynb`) is designed to run on Google Colab with GPU acceleration.

## Model

- **Base model**: [`FacebookAI/roberta-base`](https://huggingface.co/FacebookAI/roberta-base)
- **Library**: HuggingFace `transformers` v5.0.0
- **Optimizer**: AdamW, lr=1e-5
- **Batch size**: 8
- **Epochs**: 20

## Group Members

| Name | Student ID | Contribution |
|---|---|---|
| Alexandros Gkritzelis | 2104132 | Task 1.1 & 1.2 |
| Nohémi Cosster | 1246538 | Task 1.3 & 1.4 |
| Claudia Yanez | 2089493 | Task 2.1 & 2.2 |
| Furkan Öncü | 2145958 | Task 2.3 |
| Auke Hilbrands | 2154894 | Task 3.1, 3.2 & final checks |

## Reference

Logan IV, R. L., Balažević, I., Wallace, E., Petroni, F., Singh, S., & Riedel, S. (2021). [*Cutting Down on Prompts and Parameters: Simple Few-Shot Learning with Language Models*](https://aclanthology.org/2021.naacl-main.208/). NAACL 2021.
