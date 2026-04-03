# LAP Training Flow

This document details the complete training pipeline for the Language-Action Pre-Training (LAP) model. It traces the journey of data from loading to backward pass, including how the codebase utilizes JAX/Flax/NNX for high-performance distributed training.

## 1. High-Level Architecture

The training flow relies heavily on Google's JAX ecosystem, specifically utilizing the new **Flax NNX** API for neural networks, **Optax** for optimization, and **JAX sharding** for multi-device/multi-host distributed execution.

The entry point for training is `scripts/train.py`. The model leverages a modified Gemma architecture, functioning as a Vision-Language-Action (VLA) model where visual features and textual inputs are mixed with action diffusion mechanisms.

## 2. Environment & Device Initialization

### 2.1 TPU / GPU setup (`scripts/train.py`)
- **Device Mesh:** The process starts by querying available devices and initializing JAX distributed training (`jax.distributed.initialize()`).
- **Cross-Region Prevention:** If using TPUs and Google Cloud Storage (GCS) buckets, the `prevent_cross_region()` check ensures that the host region matches the GCS region, preventing excessive latency and data transfer costs.
- **Mesh Creation (`mh_sharding.py`):** The logical mesh is created using `mesh_utils.create_device_mesh`.
  - The mesh typically splits devices into two axes: `batch` (data parallelism) and `fsdp` (Fully Sharded Data Parallelism).
  - Devices are split based on the `fsdp_devices` configuration parameter. For instance, `devmesh.reshape(P * dp_per_host, fsdp_devices)` creates a logical 2D grid where batches are split across the first dimension, and model weights are sharded across the second.

## 3. Data Pipeline: Loading, Preprocessing, and Formatting

Data in LAP uses RLDS (Robotics Learning Dataset) or standard PyTorch formats but optimizes heavily for iterable streams compatible with JAX.

### 3.1 Loading & Mixing (`dataset_mixer.py`)
- **Class `OXEDatasets`:** Responsible for orchestrating multiple RLDS datasets (e.g., OXE and VQA).
- **Sampling:** Each dataset in the config gets a predefined `sample_weight`. Datasets are sampled proportionally using `dl.DLataset.sample_from_datasets`.
- **Global Normalization:** Action and proprioception statistics are normalized. `GlobalStatisticsBuilder` computes global min/max/mean/std over all provided datasets to unify the numeric scales. State encodings are specifically mapped using `state_encoding_to_type`.

### 3.2 Preprocessing (`data_loader.py`)
- **Iterable Transformation:** Transformations are wrapped inside `IterableTransformedDataset`. Since transforms are unbatched, the dataloader slices incoming batches, applies transformations independently (via JAX `tree_map`), and re-stacks them.
- **Sharding the Batch:** When data arrives on the host, `_to_device` is called. It uses `jax.make_array_from_process_local_data` (if using a NamedSharding mesh) or `jax.device_put` to distribute slices of the input batch across the local devices in the host.

### 3.3 Formatting for Model Training (`model_adapter.py`)
- Data is formatted into the `CoTObservation` (Chain-of-Thought) dataclass.
- **Image Augmentation:** Handled in `preprocess_observation`. Resizing (`resize_with_pad`) is applied first, followed by stochastic augmentations via `augmax` (RandomCrop, Resize, Rotate, ColorJitter) inside a `jax.vmap`. Masking logic ensures specific samples (like VQA) bypass augmentation.

## 4. Model Initialization & Sharding

Model weights and optimization state are held within a `TrainState` dataclass (`training_state.py`).

### 4.1 NNX State Management (`scripts/train.py`)
- **Initialization:** `train_state` is created within a `jax.eval_shape` call first. This avoids initializing huge matrices in memory directly.
- **FSDP Sharding:** `mh_sharding.fsdp_sharding` calculates the partition specs based on the size of the tensors (`min_size_mbytes`). Large parameter matrices are sharded across the `fsdp` axis, while small vectors (like biases) are replicated.
- **Partial Weight Loading:** To prevent Out-Of-Memory (OOM) errors, weights are loaded, sharded partially to match the mesh, and then JIT-compiled into the state using `jax.jit` with `donate_argnums` (which allows JAX to overwrite the input buffer in place).

## 5. The Training Loop

The core execution happens inside `ptrain_step = jax.jit(train_runner, ...)` located in `scripts/train.py`.

### 5.1 Forward Pass (`lap.py` -> `compute_loss`)
The forward pass is defined in the `LAP.compute_loss` method:
1. **Token Embedding:** `embed_prefix` processes the images (via SigLIP) and textual prompts (via Gemma LLM) into a unified sequence of prefix tokens.
2. **Action Diffusion Prep:** If action training is enabled, `prepare_suffix` generates noisy actions ($x_t$) and target noise vectors ($u_t$) following standard DDPM diffusion logic.
3. **Masking:** Crucial attention masks are built. Image tokens use bidirectional attention (ar_mask=False), textual prompts are bidirectional, but language-action (langact) tokens and diffusion suffix tokens are causally masked.
4. **LLM Forward:** `self.PaliGemma.llm` runs the core transformer forward pass using the combined tokens, masks, and position embeddings.

### 5.2 Backward Pass & Loss Calculation (`lap.py` & `scripts/train.py`)
- **Language Loss:** Next-token prediction loss (Cross Entropy) is calculated using the logits of the language tokens.
- **Action Loss:** Mean Squared Error (MSE) is computed between the predicted action noise $v_t$ and the actual added noise $u_t$.
- **Loss Weighting:** Losses are weighted based on config values (`language_loss_weight`, `action_loss_weight`, `vqa_loss_weight`). Masking arrays (`vqa_mask`, `pred_mask`) zero out irrelevant losses per-sample.
- **Gradient Computation:** Back in `scripts/train.py`, `nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)` takes the forward pass and computes the gradients with respect to the trainable parameters (`diff_state`).

### 5.3 Optimizer Update (`scripts/train.py`)
- Gradients are passed to the Optax optimizer: `updates, new_opt_state = state.tx.update(grads, state.opt_state, params)`.
- Updates are applied: `new_params = optax.apply_updates(params, updates)`.
- The new parameters are synced back to the NNX model using `nnx.update(model, new_params)`.
- **EMA (Exponential Moving Average):** If enabled, EMA parameters are updated. `jax.tree_util.tree_structure` strictly verifies that the structure of the old EMA params matches the new params before mapping the EMA calculation ($ema = decay \times ema + (1 - decay) \times new$).

## 6. Metric Calculation and Evaluation

### 6.1 Validation Pass
- The `ValidationStepRunner` handles validation loops.
- `model.compute_loss` is called with `train=False` but requests per-sample metrics.
- Validation runs without `nnx.value_and_grad` since gradients are not needed.

### 6.2 Metric Evaluation (`metrics_logging.py`)
- Metrics (like loss, gradient norm, active samples, and prediction accuracy) are bubbled up via the `has_aux=True` mechanism of `value_and_grad`.
- In `scripts/train.py`, metrics are appended to a list `infos`.
- At logging intervals, `metrics_logging.process_and_log_metrics` aggregates these metrics. It separates dataset-specific metrics (using `vqa_dataset_id`) from global metrics and handles logging them to Weights & Biases (WandB) and the console.
- **Gradient Tracking:** The framework tracks the gradient norm in bfloat16 as well as an explicit float32 cast to diagnose NaN/overflow issues commonly seen in LLM/VLA training.
