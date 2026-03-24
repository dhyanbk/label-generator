import os
import json
import random
import numpy as np
import torch
from PIL import Image
import clip

# ---------------- USER INPUT ----------------
DATASET_NAME = "Rheumatoid Arthritis Hand X-ray Dataset"
SOURCE = "Roboflow"
URL = "https://universe.roboflow.com/roboflow-100/x-ray-rheumatology"
DISEASE_NAME = "rheumatoid arthritis"
LOCATION = "hand"

IMAGE_FOLDER = "images"

device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- LOAD CLIP ----------------
print("Loading CLIP model...")
model, preprocess = clip.load("ViT-B/32", device=device)

# ============================================================
# MASSIVE LABEL POOL — grouped by category
# CLIP will score each image against ALL of these,
# then we pick the best-matching ones per image.
# ============================================================

label_pool = {
    # --- RA-Specific Findings ---
    "ra_specific": [
        "rheumatoid nodules",
        "ra nodules on hand",
        "swan neck deformity",
        "boutonniere deformity",
        "ulnar deviation of fingers",
        "z-thumb deformity",
        "hitchhiker thumb deformity",
        "pannus formation",
        "rheumatoid factor positive",
        "fibrous ankylosis",
        "bony ankylosis",
    ],
    # --- Bone and Erosion ---
    "bone_erosion": [
        "marginal bone erosion",
        "juxta-articular erosion",
        "bone erosion",
        "bone destruction",
        "cortical bone thinning",
        "subchondral cyst",
        "periarticular osteopenia",
        "bone demineralization",
        "osteolysis",
        "bony spur",
    ],
    # --- Joint Space / Cartilage ---
    "joint_cartilage": [
        "joint space narrowing",
        "cartilage loss",
        "joint space widening",
        "uniform joint narrowing",
        "asymmetric joint narrowing",
        "articular surface irregularity",
        "cartilage thinning",
    ],
    # --- Soft Tissue / Swelling ---
    "soft_tissue": [
        "soft tissue swelling",
        "periarticular swelling",
        "fusiform swelling",
        "synovial thickening",
        "synovitis",
        "tendon sheath effusion",
        "tenosynovitis",
        "joint effusion",
    ],
    # --- Joint Involvement ---
    "joint_involvement": [
        "metacarpophalangeal joint involvement",
        "proximal interphalangeal involvement",
        "wrist joint involvement",
        "distal interphalangeal sparing",
        "carpal bone involvement",
        "bilateral symmetric involvement",
        "polyarticular involvement",
        "subluxation",
    ],
    # --- Inflammation / Activity ---
    "inflammation": [
        "active joint inflammation",
        "chronic inflammatory changes",
        "periosteal reaction",
        "synovial proliferation",
        "vascular proliferation",
        "inflammatory arthropathy",
    ],
    # --- Simple / Common Terms ---
    "simple_terms": [
        "swollen joints",
        "crooked fingers",
        "hand x-ray",
        "bone damage",
        "joint pain signs",
        "stiff joints",
        "finger deformity",
        "wrist damage",
        "bone thinning",
        "joint swelling",
        "hand bones",
        "abnormal joint",
        "normal joint",
        "healthy bones",
        "bone loss",
        "joint gap",
        "twisted fingers",
        "inflamed hand",
        "damaged knuckles",
        "worn cartilage",
        "joint stiffness",
        "knuckle swelling",
        "hand deformity",
        "finger misalignment",
        "weak bones",
        "joint redness signs",
    ],
}

# Flatten all labels into one list and track categories
all_labels = []
label_to_category = {}
for category, labels in label_pool.items():
    for label in labels:
        all_labels.append(label)
        label_to_category[label] = category

print(f"Total label candidates: {len(all_labels)}")

# Stage-specific prompts for classification
stage_prompts = [
    "a hand x-ray showing completely normal healthy joints with no damage or abnormalities",
    "a hand x-ray showing very early rheumatoid arthritis with subtle periarticular swelling and mild osteopenia",
    "a hand x-ray showing moderate rheumatoid arthritis with visible joint space narrowing and early erosions",
    "a hand x-ray showing advanced rheumatoid arthritis with significant bone erosions and deformity",
    "a hand x-ray showing severe end-stage rheumatoid arthritis with joint destruction ankylosis and gross deformity",
]

stage_names = [
    "Normal",
    "Early stage",
    "Moderate stage",
    "Advanced stage",
    "Severe stage",
]

# Tokenize everything
label_tokens = clip.tokenize(all_labels).to(device)
stage_tokens = clip.tokenize(stage_prompts).to(device)

# Pre-encode text features (only once)
with torch.no_grad():
    label_text_features = model.encode_text(label_tokens)
    label_text_features /= label_text_features.norm(dim=-1, keepdim=True)

    stage_text_features = model.encode_text(stage_tokens)
    stage_text_features /= stage_text_features.norm(dim=-1, keepdim=True)


# ---------------- STAGE PREDICTION ----------------
def predict_stage(image_features):
    """Use CLIP zero-shot to classify into one of 5 stages."""
    similarity = (image_features @ stage_text_features.T).softmax(dim=-1)
    scores = similarity[0].cpu().numpy()
    best_idx = int(scores.argmax())
    return stage_names[best_idx], scores


# ---------------- SMART LABEL SELECTION ----------------
def get_unique_labels(image_features, stage, min_labels=10, max_labels=14):
    """
    Pick labels that ACTUALLY match this image, ensuring diversity:
    - Use CLIP similarity scores (not just top-N)
    - Ensure at least 1 label from each relevant category
    - Add randomness so images don't all get identical labels
    """
    similarity = (image_features @ label_text_features.T)
    scores = similarity[0].cpu().numpy()

    # Pair labels with scores
    label_scores = [(all_labels[i], float(scores[i]), label_to_category[all_labels[i]])
                    for i in range(len(all_labels))]

    # Sort by score descending
    label_scores.sort(key=lambda x: x[1], reverse=True)

    num_labels = random.randint(min_labels, max_labels)
    selected = []
    used_categories = set()
    used_labels = set()

    # --- PASS 1: Pick top label from each category (diversity) ---
    for category in label_pool.keys():
        if category == "simple_terms":
            continue  # we'll add simple terms later
        # Find the best scoring label in this category
        best_in_cat = None
        best_score = -999
        for label, score, cat in label_scores:
            if cat == category and label not in used_labels and score > best_score:
                best_in_cat = (label, score, cat)
                best_score = score
        if best_in_cat:
            selected.append(best_in_cat)
            used_labels.add(best_in_cat[0])
            used_categories.add(best_in_cat[2])

    # --- PASS 2: Fill remaining slots with top scoring unique labels ---
    # Add some randomness: from the top-30, randomly sample to fill remaining
    top_candidates = [x for x in label_scores if x[0] not in used_labels][:30]

    # Weight by score for random selection
    if top_candidates:
        cand_scores = np.array([x[1] for x in top_candidates])
        # Convert to probabilities using softmax
        cand_probs = np.exp(cand_scores - cand_scores.max())
        cand_probs = cand_probs / cand_probs.sum()

        remaining_needed = num_labels - len(selected)
        if remaining_needed > 0:
            sample_count = min(remaining_needed, len(top_candidates))
            chosen_indices = np.random.choice(
                len(top_candidates), size=sample_count, replace=False, p=cand_probs
            )
            for idx in chosen_indices:
                selected.append(top_candidates[idx])
                used_labels.add(top_candidates[idx][0])

    # --- PASS 3: Ensure at least 3 simple terms for accessibility ---
    simple_in_selected = [s for s in selected if s[2] == "simple_terms"]
    if len(simple_in_selected) < 3:
        simple_candidates = [x for x in label_scores
                             if x[2] == "simple_terms" and x[0] not in used_labels]
        needed = 3 - len(simple_in_selected)
        for sc in simple_candidates[:needed]:
            selected.append(sc)
            used_labels.add(sc[0])

    # --- Filter out "normal" labels if stage is not Normal ---
    if stage != "Normal":
        selected = [s for s in selected if s[0] not in ("normal joint", "healthy bones")]

    # Shuffle so order isn't always the same
    random.shuffle(selected)

    return [s[0] for s in selected]


# ---------------- SHORT DESCRIPTION GENERATION (max ~15 words) ----------------
def generate_description(labels, stage):
    """Build a short, natural clinical description (max 15 words) from top labels and stage."""
    # Pick 2-3 key labels to weave into the sentence (skip generic ones)
    skip = {"hand x-ray", "hand bones", "normal joint", "healthy bones"}
    key_labels = [l for l in labels if l not in skip][:3]

    if stage == "Normal":
        templates = [
            "Normal hand radiograph with healthy joints and no inflammatory changes.",
            "Hand X-ray showing normal bone density and preserved joint spaces.",
            "No erosions or deformities seen; joints appear healthy and intact.",
        ]
        return random.choice(templates)

    joining = " and ".join(key_labels[:2])

    templates = [
        f"Hand X-ray showing {stage.lower()} RA with {joining}.",
        f"{stage} rheumatoid arthritis with {joining} and {key_labels[2]}." if len(key_labels) >= 3 else f"{stage} RA showing {joining}.",
        f"Radiograph reveals {stage.lower()} RA featuring {joining}.",
        f"{stage} RA with signs of {joining} in hand joints.",
        f"Hand showing {stage.lower()} rheumatoid arthritis with {key_labels[0]}.",
    ]
    return random.choice(templates)


# ---------------- MAIN LOOP ----------------
output = []
total_files = [f for f in sorted(os.listdir(IMAGE_FOLDER)) if f.endswith((".jpg", ".jpeg", ".png"))]
total = len(total_files)

print(f"Found {total} images to process.\n")

for idx, file in enumerate(total_files, 1):
    path = os.path.join(IMAGE_FOLDER, file)
    print(f"[{idx}/{total}] Processing {file}...", end="")

    try:
        image = preprocess(Image.open(path)).unsqueeze(0).to(device)

        with torch.no_grad():
            image_features = model.encode_image(image)
            image_features /= image_features.norm(dim=-1, keepdim=True)

        # Predict stage
        stage, _ = predict_stage(image_features)

        # Get unique labels for this image
        labels = get_unique_labels(image_features, stage)

        # Generate description
        description = generate_description(labels, stage)

        output.append({
            "image_path": path,
            "dataset_name": DATASET_NAME,
            "source": SOURCE,
            "url": URL,
            "disease_name": DISEASE_NAME,
            "location": LOCATION,
            "stage": stage,
            "description": description,
            "labels": labels
        })

        print(f"  Stage: {stage} | Labels: {len(labels)}")

    except Exception as e:
        print(f"  ERROR: {e}")
        continue

# ---------------- SAVE ----------------
with open("output.json", "w") as f:
    json.dump(output, f, indent=4)

print(f"\n✅ DONE → output.json generated with {len(output)} entries")