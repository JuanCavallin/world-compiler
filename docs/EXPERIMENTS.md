# GPU experiments on synthetic levels

The local machine has a GeForce RTX 3070 Ti with 8 GiB of VRAM. All model
weights, feature caches, training data, predictions and local environments
are outside Git. The runs use development-sized data and cannot establish
quality on real game levels.

## Splits and checks

The procedural course generator produced seed 0 for point-cloud training,
with synchronized 0°, 90°, 180° and 270° rotations. The image-conditioned
decoder trained on seeds 0, 1 and 2. Both use seed 3 for evaluation. All
source layouts passed both engine round trips before use. No test layout
was supplied in the prediction prompt. The benchmark checks the raw decoder
output before calculating geometric scores. Rejected outputs receive no
IoU score. A successful export writes a Blender script, a Rojo model and a
USD stage to the benchmark output.

## Model environments

Both isolated Windows Python 3.12 environments used PyTorch 2.6.0 and
torchvision 0.21.0 with CUDA 12.4. The spatial environment also used
Transformers 4.46.1, PEFT 0.13.2, spconv-cu124 2.3.8, torch-scatter
2.1.2 from the PyG PyTorch 2.6 CUDA 12.4 wheel index, timm, addict,
SciPy, Open3D, einops and NumPy 1.26. The specialist uses Sonata's
PyTorch attention path when FlashAttention is unavailable.

The image environment used Transformers 4.51.3, Accelerate, safetensors,
Pillow and einops. The approved-access VGGT-1B-Commercial and VGGT-Omega
checkpoints were unavailable. The local research test used facebook/VGGT-1B.
Keep its license restrictions in mind before reusing any derived files.
The encoder ran frozen on the three corner views of each course. The extractor
retained 925 patch vectors of dimension 2048 per view and a nine-component
camera encoding. The decoder was HuggingFaceTB/SmolLM2-135M-Instruct.
