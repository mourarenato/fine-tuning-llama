# Project Guide: QLoRA Fine-Tuning of Llama 3.2 3B

A technical walkthrough of this repository: what the code does, the theory behind it, and how the two connect.

**Legend**
- **[Implementation]** facts taken directly from the code, configs or recorded artifacts in this repository.
- **[Theory]** general machine-learning concepts, not specific to this repository.
- **[Derived]** values computed from implementation facts (for example, parameter counts).

---

## 1. Project Overview

### Purpose [Implementation]

The project fine-tunes `unsloth/Llama-3.2-3B-Instruct` with supervised fine-tuning (SFT) on 1,000 rows of the `yahma/alpaca-cleaned` instruction dataset. It then:

1. Runs inference with the trained LoRA adapter (`chat.py`).
2. Exports a merged, 4-bit quantized GGUF model (`exportar.py`).

It is a compact learning project. The run is short (60 steps), with no evaluation set.

### Technologies [Implementation]

| Technology | Role |
| --- | --- |
| PyTorch (CUDA 12.8 wheels) | Tensor and GPU computation |
| Unsloth | 4-bit model loading, LoRA setup, memory-efficient training, GGUF export |
| PEFT | LoRA adapter implementation (used through Unsloth) |
| TRL (`SFTTrainer`) | Supervised fine-tuning loop |
| Transformers (`TrainingArguments`) | Training configuration, tokenizer, model classes |
| bitsandbytes | 4-bit quantization |
| Hugging Face `datasets` | Dataset download and `map` preprocessing |
| accelerate, xformers | Supporting libraries listed in `requirements.txt` |

Versions recorded in the checkpoint's model card and adapter config: PyTorch 2.11.0+cu128, Transformers 5.17.0, TRL 1.15.0, Datasets 4.8.5, PEFT 0.21.2. `requirements.txt` itself only constrains `torch` (`>=2.4.0,<2.15.0`) and installs Unsloth from GitHub.

---

## 2. Project Architecture

### Structure [Implementation]

```
.
├── treino.py                  # Training (entry point #1)
├── chat.py                    # Inference with the adapter (entry point #2)
├── exportar.py                # Merge + GGUF export (entry point #3)
├── requirements.txt
├── outputs/
│   ├── README.md              # Auto-generated TRL model card
│   └── checkpoint-60/         # Adapter, tokenizer files, trainer state, optimizer state
├── modelo_exportado/          # Merged model (safetensors) written by exportar.py
├── modelo_exportado_gguf/     # Q4_K_M .gguf + Ollama-style Modelfile
└── unsloth_compiled_cache/    # Auto-generated Unsloth trainer code (not hand-written)
```

### Components

| File | Responsibility |
| --- | --- |
| `treino.py` | Loads the 4-bit base model, attaches LoRA, builds the dataset, trains with `SFTTrainer` |
| `chat.py` | Loads the base model, applies the adapter from `outputs/checkpoint-60`, generates one answer |
| `exportar.py` | Loads the checkpoint, calls `save_pretrained_gguf(..., "q4_k_m")` |
| `Modelfile` | Ollama-format definition (`FROM` the GGUF, Llama 3 chat template, stop tokens, `temperature 1.5`, `min_p 0.1`) |

There is no package, config file or CLI. Each script is standalone, with hard-coded settings.

### Execution flow [Implementation]

```
treino.py ──► outputs/checkpoint-60/
                 │
                 ├──► chat.py       (base 4-bit model + load_adapter → generate)
                 └──► exportar.py   (checkpoint → merged model → GGUF Q4_K_M)
```

Run order: `python treino.py`, then `python chat.py` and/or `python exportar.py`. The two later scripts depend on `outputs/checkpoint-60`, which `treino.py` produces.

Note: `exportar.py` writes to `modelo_exportado/`, but the `.gguf` and `Modelfile` live in `modelo_exportado_gguf/`. No script creates that folder, so it was presumably arranged manually.

---

## 3. Implementation Walkthrough

### 3.1 Base model [Implementation]

`FastLanguageModel.from_pretrained` in `treino.py` loads `unsloth/Llama-3.2-3B-Instruct`. The settings are `max_seq_length=2048`, `dtype=None` (auto-detect) and `load_in_4bit=True`.

From the exported `config.json`, the architecture is `LlamaForCausalLM`:
- 28 layers
- hidden size 3072
- 24 attention heads
- 8 KV heads (grouped-query attention)
- MLP size 8192
- vocabulary 128,256

The adapter config records the actual base as `unsloth/Llama-3.2-3B-Instruct-unsloth-bnb-4bit`, Unsloth's pre-quantized variant.

### 3.2 Dataset and preprocessing [Implementation]

```python
dataset = load_dataset("yahma/alpaca-cleaned", split="train[:1000]")
dataset = dataset.map(formatting_prompts_func, batched=True)
```

- **Source:** the first 1,000 rows of the Alpaca-cleaned training split, downloaded at runtime. There is no local dataset.
- **Columns used:** `instruction` and `output`. The `input` column is ignored.
- **Formatting:** `formatting_prompts_func` fills an Alpaca-style template and appends `tokenizer.eos_token`:

```
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
{output}<EOS>
```

- **Result:** a new `text` column, which `SFTTrainer` receives via `dataset_text_field="text"`.
- **Why the EOS token matters [Theory]:** without it the model never sees an end-of-answer signal and may not stop generating.

### 3.3 Tokenization [Implementation]

There is no explicit tokenization code in the scripts:
- `FastLanguageModel.from_pretrained` returns the model's tokenizer (Llama 3 tokenizer, vocabulary 128,256).
- `SFTTrainer` tokenizes the `text` field internally (`dataset_num_proc=2`, `max_seq_length=2048`, `packing=False`, so each sample is its own sequence).
- In `chat.py`, `tokenizer([prompt], return_tensors="pt").to("cuda")` tokenizes the inference prompt.

The training text does not use the Llama 3 chat template (`<|start_header_id|>` and similar). It is raw Alpaca-formatted text. See the limitations section.

### 3.4 LoRA / QLoRA setup [Implementation]

`FastLanguageModel.get_peft_model` in `treino.py`:

| Setting | Value |
| --- | --- |
| Rank `r` | 16 |
| `lora_alpha` | 16 (scaling `alpha/r = 1`) |
| `lora_dropout` | 0 |
| `bias` | `"none"` |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Gradient checkpointing | `"unsloth"` |
| `random_state` | 3407 |

**[Derived]** Counting `r × (in + out)` per adapted layer across 28 blocks gives about 24.3 M trainable parameters. That is roughly 0.75% of the base model's ~3.2 B parameters. It matches the ~97 MB adapter file, which suggests the adapter is stored in float32.

Because the base is loaded in 4-bit and only LoRA weights are trained, this is **QLoRA**.

### 3.5 Training configuration and process [Implementation]

`SFTTrainer` with `TrainingArguments`:

| Parameter | Value |
| --- | --- |
| `per_device_train_batch_size` | 2 |
| `gradient_accumulation_steps` | 4 (effective batch size = 8) |
| `max_steps` | 60 |
| `warmup_steps` | 5 |
| `learning_rate` | 2e-4 |
| Precision | `bf16` if supported, otherwise `fp16` |
| `logging_steps` | 1 |
| `output_dir` | `outputs` |
| Optimizer, scheduler, weight decay | `TrainingArguments` defaults (not set in code) |

**Scale of the run [Derived]:**
- 60 steps × 8 samples = 480 samples seen. This is 0.48 epoch of the 1,000-row slice, matching `epoch: 0.48` in `trainer_state.json`.
- The logged learning rate rises through warmup, then decays linearly toward 0. It is about 3.6e-6 at step 60, consistent with the default linear schedule.

**Recorded result:** loss fell from about 1.71 at step 1 to about 0.93 at step 60. Individual steps are noisy (about 0.87 to 2.10). Gradient norm at the last step was about 0.29.

**Reading the result:** the downward trend shows the model is fitting the Alpaca format. The training loss alone says nothing about answer quality or generalization.

### 3.6 Saving and inference [Implementation]

**Saving:**
- At step 60 the Trainer writes `outputs/checkpoint-60/`. Its main contents:
  - `adapter_model.safetensors` and `adapter_config.json`
  - `optimizer.pt`, `scheduler.pt`, `rng_state.pth` and `trainer_state.json` (used for resuming)
  - `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja`
- Only the adapter is saved, not the full model. The base weights are re-downloaded when needed.

**Inference (`chat.py`):**
1. Load the same 4-bit base model.
2. `model.load_adapter("outputs/checkpoint-60")`.
3. `FastLanguageModel.for_inference(model)` enables Unsloth's faster generation path.
4. Build the Alpaca prompt with an empty response slot and call `model.generate(max_new_tokens=256, temperature=0.7, top_p=0.9)`.
5. Decode and print the text after `### Response:`.

The question is the hard-coded `pergunta` variable (in Portuguese). It is a one-shot script, not a chat loop.

**Export (`exportar.py`):**
- It loads `outputs/checkpoint-60` and calls `save_pretrained_gguf("modelo_exportado", tokenizer, quantization_method="q4_k_m")`.
- This merges the adapter into the base weights and quantizes to GGUF Q4_K_M. The result is about 2 GB, for llama.cpp-compatible runtimes. The `Modelfile` is in Ollama's format.
- `modelo_exportado/` also holds the merged 16-bit safetensors, which is an intermediate product of the export (about 3.2 GB).

---

## 4. Fine-Tuning Fundamentals [Theory]

### 4.1 What fine-tuning is

A pretrained language model has learned general language patterns by predicting the next token on huge corpora. **Fine-tuning** continues training on a smaller, targeted dataset, so the model adapts its behavior to a task, style, format or domain. It solves the gap between a general model and the specific behavior you need.

**Example:** a base chat model answers in varied formats. After fine-tuning on examples that always return strict JSON, it produces JSON consistently, even with a very short prompt.

### 4.2 How training updates weights

One training step:

1. **Forward pass:** the model predicts a probability distribution for each next token.
2. **Loss:** cross-entropy compares predictions with the actual next tokens. Lower loss means a higher probability for the correct token.
3. **Backward pass:** backpropagation computes the gradient of the loss with respect to each trainable parameter.
4. **Optimizer step:** an optimizer (typically AdamW) updates the parameters, roughly `w ← w − lr × (adjusted gradient)`.
5. Repeat over many batches.

Because training is autoregressive, a sample's tokens are predicted from the tokens before them. The whole text (prompt and response) contributes to the loss unless it is masked.

### 4.3 Key terms

- **Epoch:** one full pass over the training data.
- **Batch:** the samples processed together for one gradient computation. **Gradient accumulation** sums gradients over several small batches before one update. This simulates a larger batch with less memory.
- **Step:** one optimizer update.
- **Learning rate:** the size of each update. Too high is unstable or forgets prior knowledge. Too low learns slowly.
- **Warmup and scheduler:** the learning rate ramps up at the start and typically decays afterward.
- **Loss:** the training objective. It should fall during training, but must be paired with validation loss and task-level evaluation to tell learning from memorization.
- **Sequence length:** the maximum tokens per sample. Longer sequences use more memory.
- **Precision (bf16, fp16):** lower-precision formats that reduce memory and speed up training.

### 4.4 LoRA and QLoRA

- **Full fine-tuning** updates every weight. This needs gradients and optimizer states for billions of parameters, so it takes a lot of GPU memory.
- **LoRA (Low-Rank Adaptation):** freezes the original weight matrix `W` and learns a small update `ΔW = B·A`, where `A` and `B` have a small rank `r`. The effective weight is `W + (alpha/r)·B·A`. Only `A` and `B` are trained, usually well under 1–2% of the parameters.
  - The adapter is small and can be swapped or merged into `W`.
  - It is a **PEFT** (parameter-efficient fine-tuning) method.
- **QLoRA:** LoRA applied on a base model whose frozen weights are quantized to 4 bits. Gradients flow through the quantized weights into the adapters. This cuts memory use enough to fine-tune billion-parameter models on a single consumer or workstation GPU, with generally modest quality loss.
- **Quantization:** storing weights with fewer bits, for example 4 instead of 16. It saves memory at some precision cost.

### 4.5 Fine-tuning vs. RAG vs. prompt engineering

| | Prompt engineering | RAG | Fine-tuning |
| --- | --- | --- | --- |
| What changes | The input text | The context, via retrieved documents | The model's weights |
| Best for | Quick control and prototyping | Up-to-date or private knowledge, citations | Consistent style, format or domain behavior, shorter prompts |
| Cost | Lowest | Retrieval infrastructure | Data, GPUs and evaluation |
| Updating knowledge | Edit the prompt | Update the index | Retrain |
| Weakness | Limited by context and consistency | Depends on retrieval quality | Poor at reliably adding new facts; can degrade general ability |

They combine well, for example a fine-tuned model with RAG and a good prompt.

### 4.6 When fine-tuning is worth it

- Prompting and RAG cannot deliver consistent enough behavior.
- You need a specific output format, tone or domain skill, or lower latency and cost from shorter prompts or a smaller model.
- You have enough clean, representative examples and a way to evaluate the results.
- It is a weak choice for frequently changing facts, or when you have little data and no evaluation.

---

## 5. Theory Applied to This Project

| Concept | Where it appears |
| --- | --- |
| Starting from a pretrained model | `FastLanguageModel.from_pretrained("unsloth/Llama-3.2-3B-Instruct")` in `treino.py` |
| Quantization (QLoRA base) | `load_in_4bit=True` (`treino.py`, `chat.py`, `exportar.py`) |
| LoRA adapters / PEFT | `get_peft_model(r=16, lora_alpha=16, target_modules=[...])` |
| Memory saving during backprop | `use_gradient_checkpointing="unsloth"` |
| Supervised data in prompt format | `prompt_template` and `formatting_prompts_func`; `load_dataset(...)` and `.map(...)` |
| Teaching the stop signal | `+ EOS_TOKEN` in `formatting_prompts_func` |
| Next-token loss | Handled inside `SFTTrainer` on the `text` field (`dataset_text_field="text"`) |
| Batch and gradient accumulation | `per_device_train_batch_size=2`, `gradient_accumulation_steps=4` |
| Learning rate and warmup | `learning_rate=2e-4`, `warmup_steps=5` (+ default linear decay, [Derived] from `trainer_state.json`) |
| Training length | `max_steps=60`, not epochs (about 0.48 epoch) |
| Mixed precision | `bf16=torch.cuda.is_bf16_supported()` with an `fp16` fallback |
| The weight update loop | `trainer.train()` |
| Checkpoint saved | `outputs/checkpoint-60/` |
| Adapter reuse at inference | `model.load_adapter(...)` and `FastLanguageModel.for_inference(model)` (`chat.py`) |
| Sampling randomness | `temperature=0.7`, `top_p=0.9` in `model.generate` |
| Merge and quantize for deployment | `save_pretrained_gguf(..., quantization_method="q4_k_m")` (`exportar.py`) |

**Worked example [Derived].** For one training sample with `instruction="Name three primary colors."` and `output="Red, blue and yellow."`:
1. `formatting_prompts_func` produces the template text ending with `Red, blue and yellow.<EOS>`.
2. The tokenizer converts it to token IDs.
3. The model predicts each next token; loss is averaged over tokens.
4. Eight such samples (2 × 4 accumulation) feed one optimizer step that updates only the LoRA matrices. The 4-bit base weights stay frozen.

---

## 6. Limitations and Potential Improvements

### Limitations [Implementation]

- **Prompt-format mismatch:** an Instruct model is trained and queried with an Alpaca-style prompt, not the Llama 3 chat template. The `Modelfile` uses the Llama 3 template, so behavior in Ollama can differ from `chat.py`. The `Modelfile` also sets `temperature 1.5`.
- **No evaluation:** no validation split, validation loss or benchmark. The only signal is training loss.
- **Very short run:** 480 samples seen, less than one epoch. Large behavior changes are unlikely and results will be noisy.
- **Loss on the whole sequence:** instruction tokens are trained on as well as the response. There is no response-only masking.
- **Dataset use:** the `input` column of Alpaca is dropped, so tasks that need extra context are not represented. Data is English, but the test question in `chat.py` is Portuguese.
- **Reproducibility:** dependencies are mostly unpinned and Unsloth is installed from `main`. The scripts rely on Unsloth's patched TRL behavior, for example passing `dataset_text_field` and `max_seq_length` directly to `SFTTrainer`.
- **Hard-coded settings:** paths such as `outputs/checkpoint-60`, the question and the sampling parameters are fixed in the code.
- **Hardware:** the scripts require an NVIDIA GPU (`.to("cuda")`).
- **Export layout:** `exportar.py` writes to `modelo_exportado/`, while the GGUF lives in `modelo_exportado_gguf/`, so the repository layout and the script disagree.
- **Single seed and single run:** there are no comparisons, such as a base-model baseline.

### Potential improvements [Suggestions, not implemented]

- Format data with the Llama 3 chat template (`tokenizer.apply_chat_template`) for training, `chat.py` and the `Modelfile`.
- Train on responses only, so loss covers only the assistant answer.
- Use the dataset's `input` field, and hold out a validation split with periodic evaluation.
- Train for more steps or epochs, then compare the base and fine-tuned models on a fixed prompt set or benchmark.
- Pin dependency versions, and move hyperparameters and paths to a config file or CLI arguments.
- Turn `chat.py` into an interactive loop, and save the adapter explicitly (`model.save_pretrained`) to a stable path.
- Write the GGUF export to the same folder the repository documents.
- Consider a domain-specific dataset in the target language if the goal is a real application.
