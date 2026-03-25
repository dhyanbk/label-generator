# Label Generator

Utilities for generating and mapping labels/facts to medical images.

## Files in this repository

- `run.py`
  - Uses OpenAI CLIP to analyze images and generate disease stage, labels, and a short description.
  - Input folder: `images/`
  - Output file: `output.json`

- `map_images_to_facts_medmodel.py`
  - Uses Microsoft BiomedCLIP (via `open_clip`) to map text facts to images using cosine similarity.
  - Performs unique greedy matching: each fact is assigned to one different image.
  - Writes a CSV of `image_id -> fact` and copies selected images into a mapped folder.

## What `map_images_to_facts_medmodel.py` does

1. Loads facts from a CSV file (column name must be `Fact`).
2. Recursively collects images from the images root folder (`.jpg`, `.jpeg`, `.png`).
3. Encodes all images and all facts using BiomedCLIP embeddings.
4. Computes similarity matrix between every fact and image.
5. Greedily assigns each fact to the best currently unused image.
6. Saves results to CSV and copies mapped images to output folder.

## Typical use cases

- Build one-to-one image/fact datasets for medical labeling.
- Quickly pair clinical facts with the most semantically relevant images.
- Prepare mapped subsets for downstream training, QA, or review.

## Requirements

Install Python dependencies (recommended in a virtual environment):

```bash
pip install torch pillow tqdm open_clip_torch
```

`run.py` also requires:

```bash
pip install numpy
pip install git+https://github.com/openai/CLIP.git
```

## Usage

### 1) CLIP label generation

```bash
python run.py
```

Expected:
- Reads images from `images/`
- Writes `output.json`

### 2) Map images to facts with BiomedCLIP

```bash
python map_images_to_facts_medmodel.py \
  --images-root images \
  --facts-csv "Dermatology_facts (1).csv" \
  --out-csv mapped_image_facts.csv \
  --mapped-images-dir "mapped image" \
  --max-facts 250 \
  --batch-size 64
```

Optional flags:
- `--device cpu|cuda` (default: auto)
- `--max-facts` limit number of facts loaded
- `--batch-size` tune speed/memory

## Input and output details for mapping script

Inputs:
- Image root directory, recursively scanned.
- Facts CSV with a header named `Fact`.

Outputs:
- CSV (default `mapped_image_facts.csv`) with columns:
  - `image_id`
  - `facts`
- Folder (default `mapped image/`) containing copied matched images.

## Notes

- The mapping script requires at least as many images as facts for unique matching.
- If no embeddings can be generated, the script exits with an error.
- First model load may take time because weights are downloaded.
