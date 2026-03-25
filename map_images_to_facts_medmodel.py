import argparse
import csv
import shutil
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
import open_clip

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
MODEL_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


def load_facts(path: Path, max_facts: int) -> list[str]:
    out: list[str] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fact = (row.get("Fact") or "").strip()
            if fact:
                out.append(fact)
            if max_facts > 0 and len(out) >= max_facts:
                break
    return out


def collect_images(images_root: Path) -> list[Path]:
    images: list[Path] = []
    for p in images_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            images.append(p)
    images.sort()
    return images


def encode_images(model, preprocess, device: str, image_paths: list[Path], batch_size: int) -> torch.Tensor:
    feats: list[torch.Tensor] = []
    for i in tqdm(range(0, len(image_paths), batch_size), desc="Encoding images"):
        batch_paths = image_paths[i : i + batch_size]
        imgs = []
        valid_count = 0
        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB")
                imgs.append(preprocess(img))
                valid_count += 1
            except Exception:
                pass

        if valid_count == 0:
            continue

        x = torch.stack(imgs).to(device)
        with torch.no_grad():
            emb = model.encode_image(x)
            emb = emb / emb.norm(dim=-1, keepdim=True)
        feats.append(emb.cpu())

    if not feats:
        raise SystemExit("No image embeddings were generated")

    return torch.cat(feats, dim=0)


def encode_texts(model, tokenizer, device: str, facts: list[str], batch_size: int) -> torch.Tensor:
    feats: list[torch.Tensor] = []
    for i in tqdm(range(0, len(facts), batch_size), desc="Encoding facts"):
        batch = facts[i : i + batch_size]
        tokens = tokenizer(batch).to(device)
        with torch.no_grad():
            emb = model.encode_text(tokens)
            emb = emb / emb.norm(dim=-1, keepdim=True)
        feats.append(emb.cpu())

    if not feats:
        raise SystemExit("No text embeddings were generated")

    return torch.cat(feats, dim=0)


def greedy_unique_mapping(sim: torch.Tensor) -> list[tuple[int, int, float]]:
    # sim shape: [num_facts, num_images]
    num_facts, num_images = sim.shape
    used_images: set[int] = set()
    mappings: list[tuple[int, int, float]] = []

    for fact_idx in range(num_facts):
        row = sim[fact_idx]
        sorted_idx = torch.argsort(row, descending=True)
        chosen_img = None
        chosen_score = None
        for img_idx_t in sorted_idx:
            img_idx = int(img_idx_t.item())
            if img_idx not in used_images:
                chosen_img = img_idx
                chosen_score = float(row[img_idx].item())
                break

        if chosen_img is None:
            continue

        used_images.add(chosen_img)
        mappings.append((fact_idx, chosen_img, chosen_score if chosen_score is not None else 0.0))

    return mappings


def write_outputs(
    out_csv: Path,
    mapped_images_dir: Path,
    mappings: list[tuple[int, int, float]],
    facts: list[str],
    image_paths: list[Path],
) -> None:
    if mapped_images_dir.exists():
        shutil.rmtree(mapped_images_dir)
    mapped_images_dir.mkdir(parents=True, exist_ok=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "facts"])
        writer.writeheader()

        for fact_idx, img_idx, _score in mappings:
            src = image_paths[img_idx]
            writer.writerow({"image_id": src.stem, "facts": facts[fact_idx]})

            dst = mapped_images_dir / src.name
            if dst.exists():
                dst = mapped_images_dir / f"{src.stem}__dup{src.suffix}"
            shutil.copy2(src, dst)


def main() -> int:
    parser = argparse.ArgumentParser(description="Map facts to images with BiomedCLIP similarity")
    parser.add_argument("--images-root", default="images")
    parser.add_argument("--facts-csv", default="Dermatology_facts (1).csv")
    parser.add_argument("--out-csv", default="mapped_image_facts.csv")
    parser.add_argument("--mapped-images-dir", default="mapped image")
    parser.add_argument("--max-facts", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cpu", "cuda"],
    )
    args = parser.parse_args()

    images_root = Path(args.images_root)
    facts_csv = Path(args.facts_csv)
    out_csv = Path(args.out_csv)
    mapped_images_dir = Path(args.mapped_images_dir)

    if not images_root.exists():
        raise SystemExit(f"Images root not found: {images_root}")
    if not facts_csv.exists():
        raise SystemExit(f"Facts CSV not found: {facts_csv}")

    print("Loading medical model (BiomedCLIP)...")
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_ID)
    tokenizer = open_clip.get_tokenizer(MODEL_ID)
    model = model.to(args.device)
    model.eval()

    facts = load_facts(facts_csv, args.max_facts)
    if not facts:
        raise SystemExit("No facts found")

    image_paths = collect_images(images_root)
    if not image_paths:
        raise SystemExit("No images found")

    if len(image_paths) < len(facts):
        raise SystemExit("Not enough images to do unique mapping")

    print(f"Facts: {len(facts)}")
    print(f"Images: {len(image_paths)}")

    image_emb = encode_images(model, preprocess, args.device, image_paths, args.batch_size)
    text_emb = encode_texts(model, tokenizer, args.device, facts, args.batch_size)

    # cosine similarity since embeddings are normalized
    sim = text_emb @ image_emb.T

    mappings = greedy_unique_mapping(sim)
    if len(mappings) < len(facts):
        print(f"Warning: mapped {len(mappings)} out of {len(facts)} facts")

    write_outputs(out_csv, mapped_images_dir, mappings, facts, image_paths)

    print(f"Wrote mapped CSV: {out_csv}")
    print(f"Mapped rows: {len(mappings)}")
    print(f"Mapped images folder: {mapped_images_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
