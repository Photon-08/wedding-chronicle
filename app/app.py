import csv
import io
import logging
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

from uuid import uuid4

from storage import storage_backend

from config import (
    BASE_DIR,
    CHECKPOINT_PATH,
    UPLOADED_PHOTOS_PREFIX,
    REGISTERED_PEOPLE_PREFIX,
    MAX_UPLOAD_SIZE
)
import mimetypes
from fastapi.responses import Response
from google.api_core.exceptions import PreconditionFailed

# --------------------------------------------------
# Configuration
# --------------------------------------------------
logger = logging.getLogger(__name__)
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

        filename = f"{uuid4().hex}.jpg"

        object_key = (
            f"uploaded_photos/predicted_images/"
            f"{predicted_class}/{filename}"
        )

        buffer = io.BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=95,
            optimize=True
        )

        storage_backend.upload(
            key=object_key,
            data=buffer.getvalue(),
            content_type="image/jpeg",
            create_only=True
        )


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
def register_person(
    name: str = Form(...),
    file: UploadFile = File(...)
):
    """
    Register a person's reference photograph.

    Local:
        registered_people/<name>/reference.jpg

    GCS:
        gs://BUCKET/registered_people/<name>/reference.jpg
    """

    clean_name = validate_person_name(name)

    # Validate content type
    if file.content_type not in ALLOWED_CONTENT_TYPES:

        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG, PNG or WEBP photograph."
        )

    object_key = (
        f"registered_people/{clean_name}/reference.jpg"
    )

    try:

        # Check existing registration
        if storage_backend.list_files(
            f"registered_people/{clean_name}"
        ):

            raise HTTPException(
                status_code=409,
                detail=(
                    "This name is already registered. "
                    "Use the returning-user option "
                    "to retrieve your photos."
                )
            )

        # Read uploaded photograph
        image_bytes = file.file.read(
            MAX_UPLOAD_SIZE + 1
        )

        if len(image_bytes) > MAX_UPLOAD_SIZE:

            raise HTTPException(
                status_code=413,
                detail="The uploaded photograph is too large."
            )

        if not image_bytes:

            raise HTTPException(
                status_code=400,
                detail="The uploaded photograph is empty."
            )

        # Validate and preprocess photograph
        with Image.open(io.BytesIO(image_bytes)) as source:

            if source.width * source.height > 40_000_000:

                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions are too large."
                )

            image = ImageOps.exif_transpose(
                source
            ).convert("RGB")

        # Convert photograph to JPEG in memory
        buffer = io.BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=95,
            optimize=True
        )

        # Save using the configured storage backend
        storage_backend.upload(
            key=object_key,
            data=buffer.getvalue(),
            content_type="image/jpeg",
            create_only=True
        )

    except HTTPException:

        raise

    except (PreconditionFailed, FileExistsError):

        raise HTTPException(
            status_code=409,
            detail="This name is already registered."
        )

    except (
        UnidentifiedImageError,
        Image.DecompressionBombError
    ):

        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid photograph."
        )

    except Exception:

        logger.exception("Registration failed")

        raise HTTPException(
            status_code=500,
            detail="Registration failed. Please try again."
        )

    return {
        "status": "registered",
        "name": clean_name,
        "message": "Your face reference has been saved."
    }




@app.post("/retrieve")
def retrieve_person_photos(
    person: str = Form(...)
):
    """
    Search for photographs belonging to a
    registered person.

    Face search runs on demand using DeepFace
    and PostgreSQL with pgvector.

    Photographs may be stored locally or in GCS.
    """

    clean_name = validate_person_name(person)

    try:

        # Check whether the person is registered
        reference_files = storage_backend.list_files(
            f"registered_people/{clean_name}"
        )

        if not reference_files:

            raise HTTPException(
                status_code=404,
                detail=(
                    "We could not find a registration "
                    "for that name. "
                    "Please register your face first."
                )
            )

        # Import lazily so DeepFace does not need
        # to initialize during FastAPI startup.
        from face_search import search_person

        # Execute face search directly
        rows = search_person(
            person_name=clean_name,
            top_k=100,
            save_csv=False
        )

        images = []

        for row in rows:

            image_name = row.get("image_name")

            if not isinstance(image_name, str):

                continue

            image_name = image_name.strip()

            if not image_name:

                continue

            # Validate the stored relative image path
            relative_path = PurePosixPath(image_name)

            if (
                relative_path.is_absolute()
                or ".." in relative_path.parts
                or "\\" in image_name
            ):

                continue

            # Construct persistent storage key
            object_key = (
                f"uploaded_photos/{image_name}"
            )

            # Ignore stale database records
            # whose photographs no longer exist.
            if not storage_backend.exists(object_key):

                continue

            images.append({

                "filename": relative_path.name,

                "image_name": image_name,

                "url": (
                    "/gallery/"
                    + quote(image_name, safe="/")
                ),

                "distance": row.get("distance"),

                "confidence": row.get("confidence")
            })

        return {
            "person": clean_name,
            "count": len(images),
            "images": images
        }

    except HTTPException:

        raise

    except FileNotFoundError:

        raise HTTPException(
            status_code=404,
            detail="Reference photograph not found."
        )

    except Exception:

        logger.exception("Face retrieval failed")

        raise HTTPException(
            status_code=500,
            detail=(
                "Photo retrieval failed. "
                "Please try again."
            )
        )



@app.get("/gallery/{image_path:path}")
def get_gallery_image(image_path: str):

    object_key = f"uploaded_photos/{image_path}"

    try:

        if not storage_backend.exists(object_key):

            raise HTTPException(
                status_code=404,
                detail="Photograph not found."
            )

        image_bytes = storage_backend.download(
            object_key
        )

    except ValueError:

        raise HTTPException(
            status_code=400,
            detail="Invalid image path."
        )

    media_type = (
        mimetypes.guess_type(image_path)[0]
        or "application/octet-stream"
    )

    return Response(
        content=image_bytes,
        media_type=media_type
    )
