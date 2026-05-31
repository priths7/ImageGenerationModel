# CODEBASE_CONTEXT.md

## 1. Project Objective & Core Topology
This system is a pure, single-process, from-scratch PyTorch implementation of the Stable Diffusion inference pipeline. Its primary objective is to generate images from text prompts (and optionally input images) without relying on heavy external wrapper libraries like `diffusers`.

**Execution Architecture:**
- **Single-Process Topology:** The architecture operates exclusively as a standalone Python inference pipeline. It is not currently wrapped in a server, CLI, or distributed system. All computation happens synchronously in the single process invoking the `generate` function.
- **Inference-Only Model:** This is strictly an inference system. There are no training loops, loss functions, or backward pass computations.
- **Execution Boundaries:**
  - **Data Boundary:** Raw weights are ingested via standard `.ckpt` files (e.g., Stable Diffusion v1.5), mapped from their original Hugging Face/CompVis naming conventions to this project's custom internal layer names, and loaded into memory.
  - **Hardware Boundary:** Computations can be cleanly shifted between devices (e.g., CPU to GPU/MPS) to manage VRAM footprints, particularly utilizing an "idle device" pattern in the pipeline to offload idle sub-models.

## 2. Exhaustive Tech Stack & Ecosystem Map

- **Python (3.11.3):** The core runtime language.
- **PyTorch (2.0.1):** The primary tensor manipulation, neural network, and automatic differentiation framework (though gradients are disabled via `torch.no_grad()`). It handles all core model operations, tensor allocations, and device management (CPU/CUDA/MPS).
- **NumPy (1.25.0):** Used for lightweight numerical operations, specifically for generating deterministic timestep schedules and basic image array manipulation before crossing the PyTorch tensor boundary.
- **Transformers (4.33.2):** Specifically utilized for its `tokenizer` (typically CLIP tokenizer). Responsible for mapping raw text strings into padded numerical token sequences (input IDs) before they are fed into the custom CLIP text encoder.
- **Pillow / PIL (9.5.0):** Responsible for raw image loading, resizing, and pixel extraction when using the image-to-image pipeline (providing the initial latent noise baseline).
- **Tqdm (4.65.0):** Provides CLI progress bars for the inference diffusion loop (DDPM noise reduction steps).
- **Lightning (2.0.9):** Listed in requirements, historically relevant for loading checkpoints from PyTorch Lightning based training runs, though not actively used for any training loops in this repository.

## 3. Codebase Directory & File Mapping

```
.
├── requirements.txt         # Defines strict version boundaries for the Python ecosystem (PyTorch, numpy, transformers).
├── README.md                # High-level overview and pointer to the demo notebook.
└── sd/                      # The core inference pipeline package.
    ├── attention.py         # Implements custom SelfAttention and CrossAttention mechanisms used across CLIP, UNet, and VAE components.
    ├── clip.py              # A custom PyTorch implementation of the CLIP text encoder (Token Embedding, Positional Embedding, Attention layers) to condition the diffusion process.
    ├── ddpm.py              # Implements the Denoising Diffusion Probabilistic Models (DDPM) noise scheduler, handling timestep variance, alpha/beta scaling, and noise injection/removal.
    ├── decoder.py           # The VAE Decoder component: transforms the low-dimensional latent space representations back into high-fidelity RGB pixel space (Batch, 3, Height, Width).
    ├── diffusion.py         # The core U-Net denoising network. Contains Residual Blocks and Time Embedding logic to predict noise at a given timestep, conditioned on CLIP text embeddings.
    ├── encoder.py           # The VAE Encoder component: transforms raw RGB input images into the low-dimensional latent space (used specifically for image-to-image generation).
    ├── model_converter.py   # Critical translation layer: maps standard CompVis/HuggingFace state_dict keys (from loaded .ckpt files) into the custom layer nomenclature used by this repository.
    ├── model_loader.py      # Responsible for instantiating the custom model classes and safely loading the translated state dictionaries into them.
    ├── pipeline.py          # The master orchestration script. Contains the `generate` function which manages the end-to-end data flow: tokenization, CLIP encoding, VAE encoding (if img2img), DDPM scheduling, U-Net diffusion looping, and VAE decoding.
    ├── demo.ipynb           # An interactive Jupyter notebook demonstrating how to initialize the tokenizer, load weights, and invoke the pipeline.
    └── add_noise.ipynb      # An interactive Jupyter notebook demonstrating the forward diffusion process (adding noise to an image via the DDPM scheduler).
```

## 4. Core Component Architecture & Data Flow

The lifecycle of an image generation request follows a strict, unidirectional data flow orchestrated by `sd/pipeline.py`:

1. **Ingestion & Text Conditioning (CLIP):**
   - The user provides a `prompt` (and optionally an `uncond_prompt` for Classifier-Free Guidance).
   - The Hugging Face `tokenizer` converts the strings into integer token sequences (padded to length 77).
   - The tokens pass through the custom `CLIP` encoder (`sd/clip.py`), generating dense contextual embeddings `(Batch_Size, 77, Dim)`.
   - The CLIP model is then offloaded to an idle device to free VRAM.

2. **Latent Space Initialization:**
   - **Text-to-Image:** A random noise tensor of shape `(Batch_Size, 4, Latents_Height, Latents_Width)` is generated via PyTorch's random generator.
   - **Image-to-Image:** An input image is converted to a tensor, scaled, and passed through the `VAE_Encoder` (`sd/encoder.py`) to create a latent representation. The `DDPMSampler` then injects a specific amount of noise into this latent based on the `strength` parameter.

3. **Iterative Denoising (Diffusion / U-Net):**
   - The `DDPMSampler` dictates a series of timesteps (e.g., 50 steps).
   - For each timestep, the current latent representation, the timestep embedding (calculated via sinusoidal frequencies), and the CLIP text embeddings are fed into the `Diffusion` U-Net (`sd/diffusion.py`).
   - The U-Net predicts the noise present in the latent representation.
   - If Classifier-Free Guidance (CFG) is enabled, the U-Net processes both conditioned and unconditioned inputs, and the outputs are extrapolated based on `cfg_scale`.
   - The `DDPMSampler` steps backward, subtracting the predicted noise to yield a slightly less noisy latent for the next step.

4. **Pixel Space Reconstruction (VAE Decoder):**
   - After the diffusion loop finishes, the fully denoised latent tensor of shape `(Batch_Size, 4, Height/8, Width/8)` is passed through the `VAE_Decoder` (`sd/decoder.py`).
   - The decoder upscales the latents back into raw RGB pixel space `(Batch_Size, 3, Height, Width)`.
   - The tensor is rescaled to `[0, 255]`, converted to `uint8` on the CPU, and returned as a numpy array representing the final image.

## 5. Architecture Decision Log (ADL)

- **From-Scratch Componentization over Pre-Packaged Libraries:** Instead of importing standard `diffusers` pipelines, this repository opts to implement the mathematical components of Stable Diffusion (Attention, DDPM, U-Net, VAE, CLIP) from scratch. This implies an architectural choice optimized for educational clarity, complete control over the tensor graph, or to minimize dependency footprint.
- **Strict VRAM Management via "Idle Devices":** The pipeline (`sd/pipeline.py`) implements an explicit `idle_device` pattern. Because running a VAE, CLIP, and U-Net concurrently can exceed standard GPU memory limits, components are aggressively shuttled between the active compute device (e.g., CUDA) and an idle device (e.g., CPU) immediately after their specific pass in the execution flow completes.
- **Precomputed Sinusoidal Time Embeddings:** In `pipeline.py`, the `get_time_embedding` function utilizes deterministic sinusoidal frequencies. The decision to compute these dynamically per timestep, rather than holding a massive lookup table in memory, trades a minuscule amount of compute for reduced memory footprint.
- **Synchronous Execution Model:** The entire `generate` loop runs sequentially and synchronously. There is no threading, multi-processing, or asynchronous DB interactions, ensuring predictable execution and preventing tensor race conditions on the GPU.
- **Custom Weight Mapping:** The project explicitly decouples its internal model architecture naming conventions from the standard CompVis/HuggingFace checkpoints. The `model_converter.py` is a forced translation boundary, ensuring the internal architecture remains pure and isn't forced to adopt messy third-party key names.

## 6. Current Implementation Status

Audit of the codebase strictly as an inference pipeline:
- [x] **Fully Implemented and Stable:**
  - Standard U-Net diffusion denoising (`sd/diffusion.py`).
  - Denoising Diffusion Probabilistic Models (DDPM) noise scheduling (`sd/ddpm.py`).
  - Text Conditioning via CLIP (`sd/clip.py`).
  - VAE Latent decoding (Latent -> Pixel) (`sd/decoder.py`).
  - VAE Latent encoding (Pixel -> Latent) for image-to-image (`sd/encoder.py`).
  - Classifier-Free Guidance (CFG).
  - VRAM management via idle device offloading.
- [ ] **Partially Implemented / In-progress:**
  - N/A. The core loops necessary for standard DDPM inference are complete.
- [ ] **Planned / Stubs:**
  - Alternative Sampling Algorithms (e.g., DDIM, Euler, DPM++). The pipeline currently only supports "ddpm" and throws a `ValueError` for unknown samplers.

## 7. Deep Research Guidance for Claude

**Session Guidance Rules & Strict Constraints:**
When operating within this repository, Claude must adhere strictly to the following constraints:
- **Never Violate Secure Deserialization Rules:** When loading model weights, you **must always** enforce `weights_only=True` in `torch.load()`. Stable Diffusion `.ckpt` files are serialized Python pickles. Failing to enforce this creates a critical Remote Code Execution (RCE) vulnerability.
- **Respect the Pure-PyTorch Constraint:** Do not suggest or implement features by importing high-level wrappers like `diffusers` or `accelerate`. Any new features (e.g., new samplers, LoRA support) must be implemented mathematically from scratch using raw PyTorch tensors.
- **Maintain the Model Converter Boundary:** Never rename the internal layers in `decoder.py`, `encoder.py`, `clip.py`, or `diffusion.py` to match external checkpoint names. All translation MUST occur inside `model_converter.py`.
- **Precomputed Frequencies Optimization:** If modifying the inference loop, utilize the existing `get_time_embedding` logic in `pipeline.py`. When calculating time embeddings, ensure frequency tensors are instantiated directly on the target device to avoid redundant CPU-to-GPU transfers during the tight DDPM loop.
- **Respect VRAM Management:** If adding new neural network components (e.g., ControlNet), you must adhere to the `to_idle()` memory management pattern established in `pipeline.py`. Ensure the new component is moved to the `idle_device` when not actively computing.
- **Strictly No Gradient Tracking:** This is an inference-only engine. Ensure that all entry points and primary tensor operations remain nested under `@torch.no_grad()` or `with torch.no_grad():` to prevent massive memory leaks from accidental computation graphs.
- **Device Agnostic Math:** Ensure all tensor initializations (e.g., `torch.randn`, `torch.tensor`) explicitly pass the `device` argument propagated from the main pipeline. Do not hardcode `.cuda()` or `.cpu()`.
