import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

# Storage configuration
STORAGE_BACKEND = os.getenv("STORAGE_BACKEND", "local")
GCS_BUCKET = os.getenv("GCS_BUCKET")

# Database configuration
DATABASE_URI = os.getenv("DEEPFACE_POSTGRES_URI")

# Storage prefixes
UPLOADED_PHOTOS_PREFIX = "uploaded_photos"
REGISTERED_PEOPLE_PREFIX = "registered_people"
FACE_SEARCH_RESULTS_PREFIX = "face_search_results"

MANIFEST_KEY = "metadata/indexed_photos.json"

# Model configuration
CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "best_model.pth"

# Application configuration
MAX_UPLOAD_SIZE = 20 * 1024 * 1024