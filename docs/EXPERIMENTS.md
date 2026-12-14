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

## Multi-view result

The trainable projector and decoder took 24 optimizer steps, covering eight
epochs over three scenes with a learning rate of 0.00006. The final training
loss was 0.02275. Greedy generation on course 3 used a limit of 850 tokens.

| Check on held-out course 3 | Result |
|---|---:|
| Syntax, bounds and engine verification | Passed |
| Collisions | 0 |
| Mean 3D IoU | 0.0780 |
| Relation accuracy | 0.5000 |
| Ramp slope error | 3.37° |
| Terrain elevation error | 0.00 m |
| Gameplay recall by ID and kind | 1.0000 |

The generated scene named itself course_1 and reproduced that training
layout except for two props. It predicted an 11 m deep course for an 18 m
deep reference. Neither spawn nor trigger overlapped its target. The high
gameplay recall only reflects matching IDs and kinds. The model overfit
the tiny training set. The generated layout passed validation and produced
all three artifact types. No trained weights or training views are published.

## Reproducing the image run

Create the verified courses locally with `sdsl_ingest.synthetic`, using seeds
0 through 3. This command creates a new shard for each seed. Use an empty
data directory. The test used only the RGB views from the renderer and DSL
files for this branch. Supply a permitted VGGT checkpoint in safetensors
format and a compatible local SmolLM2 checkpoint. Use the image environment
for extraction and training, then the root workspace for evaluation.

```powershell
python ml/multimodal/extract.py checkpoints/vggt data/courses/course_0 data/courses/course_1 data/courses/course_2 --output data/image-train
python ml/multimodal/extract.py checkpoints/vggt data/courses/course_3 --output data/image-test
python ml/multimodal/train.py checkpoints/smol data/image-train checkpoints/fusion --tune-backbone --epochs 8 --learning-rate 0.00006
python ml/multimodal/train.py checkpoints/fusion data/image-test artifacts/image-pred --predict checkpoints/fusion/projector.pt --max-new-tokens 850
uv run python -m sdsl_eval.benchmark data/image-test artifacts/image-pred artifacts/image-scores --export
```
