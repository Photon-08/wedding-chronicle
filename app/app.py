import csv
import io
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote
import os
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.responses import FileResponse
from torchvision import transforms

from training.models.baseline import BaselineModel
from gradcam import generate_gradcam


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "best_model.pth"
INDEX_PATH = BASE_DIR / "index.html"

UPLOADED_PHOTOS_DIR = BASE_DIR / "uploaded_photos"
REGISTERED_PEOPLE_DIR = BASE_DIR / "registered_people"
FACE_SEARCH_RESULTS_DIR = BASE_DIR / "face_search_results"
FACE_SEARCH_SCRIPT = BASE_DIR / "face_search.py"

CLASS_NAMES = ["Both", "Indu", "Neel", "Others"]
IMAGE_SIZE = 224
ALLOWED_CONTENT_TYPES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)


# --------------------------------------------------
# Load model and checkpoint
# --------------------------------------------------

model = BaselineModel(num_classes=len(CLASS_NAMES))

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

try:
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )
except TypeError:
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    state_dict = checkpoint["state_dict"]
else:
    state_dict = checkpoint

if state_dict and all(key.startswith("module.") for key in state_dict):
    state_dict = {
        key.replace("module.", "", 1): value
        for key, value in state_dict.items()
    }

model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()


# --------------------------------------------------
# Image preprocessing
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(title="Wedding Chronicle")


@app.get("/")
def home():
    if not INDEX_PATH.exists():
        raise HTTPException(
            status_code=500,
            detail="index.html was not found beside app.py."
        )
    return FileResponse(INDEX_PATH)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(DEVICE),
        "model_loaded": True
    }


def validate_person_name(name: str) -> str:
    """Allow readable names while blocking path traversal and unsafe paths."""
    clean_name = " ".join(name.strip().split())

    if not clean_name or len(clean_name) > 50:
        raise HTTPException(
            status_code=400,
            detail="Enter a name between 1 and 50 characters."
        )

    if clean_name in {".", ".."} or not all(
        char.isalnum() or char in {" ", "-", "_"}
        for char in clean_name
    ):
        raise HTTPException(
            status_code=400,
            detail="Use letters, numbers, spaces, hyphens or underscores in the name."
        )

    return clean_name


def safe_gallery_path(image_name: str) -> Path:
    """Resolve a CSV image path only if it stays inside uploaded_photos."""
    candidate = (UPLOADED_PHOTOS_DIR / image_name).resolve()
    root = UPLOADED_PHOTOS_DIR.resolve()

    try:
        candidate.relative_to(root)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid gallery image path.")

    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="Gallery photograph not found.")

    return candidate


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG, PNG or WEBP image."
        )

    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image).convert("RGB")

        input_tensor = transform(image).unsqueeze(0).to(DEVICE)
        target_layer = model.feature_extractor.feature_extractor.layer4[-1]

        logits, gradcam_base64 = generate_gradcam(
            model=model,
            input_tensor=input_tensor,
            target_layer=target_layer,
            target_size=(IMAGE_SIZE, IMAGE_SIZE)
        )

        probabilities = F.softmax(logits, dim=1)[0].detach().cpu()
        confidence, predicted_idx = torch.max(probabilities, dim=0)
        predicted_idx = int(predicted_idx.item())

        probability_dict = {
            CLASS_NAMES[i]: round(float(probabilities[i].item()) * 100, 2)
            for i in range(len(CLASS_NAMES))
        }

        predicted_class = CLASS_NAMES[predicted_idx]
        cwd = os.getcwd()
        folder_path = os.path.join(cwd, f"predicted_images/{predicted_class}")
        save_path = os.path.join(folder_path, predicted_class + ".jpg")

        os.makedirs(folder_path, exist_ok=True)
        image.save(save_path, format="JPEG", quality=100, optimize=True)


        return {
            "predicted_class": predicted_class,
            "confidence": round(float(confidence.item()) * 100, 2),
            "probabilities": probability_dict,
            "gradcam": f"data:image/png;base64,{gradcam_base64}"
        }

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file could not be read as an image."
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/register")
async def register_person(
    name: str = Form(...),
    file: UploadFile = File(...)
):
    """
    Save one reference photograph under registered_people/<name>/.
    A person can only register once; existing registrations are not overwritten.
    """
    clean_name = validate_person_name(name)

    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG, PNG or WEBP photograph."
        )

    person_dir = REGISTERED_PEOPLE_DIR / clean_name
    reference_path = person_dir / "reference.jpg"

    if person_dir.exists() and any(person_dir.iterdir()):
        raise HTTPException(
            status_code=409,
            detail="This name is already registered. Use the returning-user option to retrieve your photos."
        )

    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image).convert("RGB")

        # Create the person's folder only after the uploaded image is validated.
        person_dir.mkdir(parents=True, exist_ok=True)
        image.save(reference_path, format="JPEG", quality=95, optimize=True)

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file could not be read as an image."
        )

    return {
        "status": "registered",
        "name": clean_name,
        "message": "Your face reference has been saved."
    }


@app.post("/retrieve")
async def retrieve_person_photos(person: str = Form(...)):
    """
    Run the existing face_search.py search command and return matching gallery
    photographs. The gallery must already have been indexed using face_search.py.
    """
    clean_name = validate_person_name(person)
    person_dir = REGISTERED_PEOPLE_DIR / clean_name

    if not person_dir.is_dir() or not any(person_dir.glob("*")):
        raise HTTPException(
            status_code=404,
            detail="We could not find a registration for that name. Please register your face first."
        )

    if not FACE_SEARCH_SCRIPT.is_file():
        raise HTTPException(
            status_code=500,
            detail="face_search.py was not found beside app.py."
        )

    FACE_SEARCH_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = FACE_SEARCH_RESULTS_DIR / f"{clean_name}_results.csv"

    # Prevent accidentally returning a stale result file if the search fails.
    if csv_path.exists():
        csv_path.unlink()

    try:
        completed = subprocess.run(
            [
                sys.executable,
                str(FACE_SEARCH_SCRIPT),
                "search",
                "--person",
                clean_name
            ],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=300,
            check=False
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(
            status_code=504,
            detail="The photo search took too long. Please try again."
        )

    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "Face search failed.").strip()
        raise HTTPException(status_code=500, detail=detail[-1500:])

    if not csv_path.is_file():
        raise HTTPException(
            status_code=500,
            detail="Face search completed but did not produce its results CSV."
        )

    images = []
    try:
        with csv_path.open("r", newline="", encoding="utf-8-sig") as csv_file:
            reader = csv.DictReader(csv_file)

            for row in reader:
                image_name = (row.get("image_name") or "").strip()
                if not image_name:
                    continue

                try:
                    image_path = safe_gallery_path(image_name)
                except HTTPException:
                    # Ignore entries whose files are no longer in the gallery.
                    continue

                images.append({
                    "filename": image_path.name,
                    "image_name": image_name,
                    "url": "/gallery/" + quote(image_name, safe="/"),
                    "distance": row.get("distance"),
                    "confidence": row.get("confidence")
                })

    except (OSError, csv.Error) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not read face-search results: {exc}"
        )

    return {
        "person": clean_name,
        "count": len(images),
        "images": images
    }


@app.get("/gallery/{image_path:path}")
def get_gallery_image(image_path: str):
    """Serve only files located inside uploaded_photos."""
    image_file = safe_gallery_path(image_path)
    return FileResponse(image_file)
