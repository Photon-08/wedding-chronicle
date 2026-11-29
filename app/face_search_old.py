
import os
import json
import argparse
import traceback
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from deepface import DeepFace


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

# Load .env from the same directory as this script
load_dotenv(BASE_DIR / ".env")

DATABASE_URI = os.getenv("DEEPFACE_POSTGRES_URI")

DATABASE_TYPE = "pgvector"
MODEL_NAME = "Facenet512"
DETECTOR_BACKEND = "retinaface"
DISTANCE_METRIC = "cosine"

# Keep these settings identical for indexing and searching
ALIGN = True
L2_NORMALIZE = True
NORMALIZATION = "base"

# ANN uses a candidate limit. Increase this for larger galleries.
DEFAULT_TOP_K = 100

GALLERY_DIR = BASE_DIR / "uploaded_photos"
PEOPLE_DIR = BASE_DIR / "registered_people"

MANIFEST_PATH = BASE_DIR / "indexed_photos.json"
RESULTS_DIR = BASE_DIR / "face_search_results"

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".heic"
}


# =========================================================
# COMMON UTILITIES
# =========================================================

def validate_configuration():

    if not DATABASE_URI:
        raise RuntimeError(
            "DEEPFACE_POSTGRES_URI is missing from .env"
        )


def get_images(directory):

    if not directory.exists():
        raise FileNotFoundError(
            f"Directory does not exist: {directory}"
        )

    return sorted(
        path for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def load_manifest():

    if not MANIFEST_PATH.exists():
        return {}

    with open(MANIFEST_PATH, "r") as file:
        return json.load(file)


def save_manifest(manifest):

    with open(MANIFEST_PATH, "w") as file:
        json.dump(manifest, file, indent=4)


def get_image_key(image_path):

    return str(image_path.relative_to(GALLERY_DIR))


def get_file_signature(image_path):

    stat = image_path.stat()

    return {
        "size": stat.st_size,
        "mtime": stat.st_mtime
    }


# =========================================================
# 1. INDEX WEDDING PHOTOGRAPHS
# =========================================================

def index_gallery():

    validate_configuration()

    images = get_images(GALLERY_DIR)
    manifest = load_manifest()

    print(f"\nFound {len(images)} photographs.")

    indexed_count = 0
    skipped_count = 0
    failed_count = 0

    for index, image_path in enumerate(images, start=1):

        image_key = get_image_key(image_path)
        signature = get_file_signature(image_path)

        # Skip photographs that have not changed
        if manifest.get(image_key) == signature:

            skipped_count += 1

            print(
                f"[{index}/{len(images)}] Skipped: {image_key}"
            )

            continue

        print(
            f"[{index}/{len(images)}] Indexing: {image_key}"
        )

        try:

            result = DeepFace.register(
                img=str(image_path),
                img_name=image_key,
                model_name=MODEL_NAME,
                detector_backend=DETECTOR_BACKEND,
                database_type=DATABASE_TYPE,
                connection_details=DATABASE_URI,
                enforce_detection=True,
                align=ALIGN,
                l2_normalize=L2_NORMALIZE,
                normalization=NORMALIZATION
            )

            inserted = result.get("inserted", 0)

            # Only mark the image as processed after successful
            # registration. Zero can mean duplicate embeddings.
            manifest[image_key] = signature
            save_manifest(manifest)

            indexed_count += 1

            print(f"    Faces inserted: {inserted}")

        except Exception as error:

            failed_count += 1

            print(f"    ERROR: {error}")
            traceback.print_exc()

    print("\n========== INDEXING SUMMARY ==========")
    print(f"New photographs processed : {indexed_count}")
    print(f"Already indexed            : {skipped_count}")
    print(f"Failed                     : {failed_count}")
    print("======================================")


# =========================================================
# 2. SEARCH FOR ONE REGISTERED PERSON
# =========================================================

def search_person(person_name, top_k=DEFAULT_TOP_K):

    validate_configuration()

    person_dir = PEOPLE_DIR / person_name

    if not person_dir.exists():
        raise FileNotFoundError(
            f"No registered person found: {person_name}"
        )

    reference_images = get_images(person_dir)

    if not reference_images:
        print("No reference photographs found.")
        return

    print(f"\nSearching for: {person_name}")
    print(f"Reference photographs: {len(reference_images)}")
    print(f"Maximum candidates per query face: {top_k}")

    matches = {}

    for reference_image in reference_images:

        print(
            f"\nUsing reference: {reference_image.name}"
        )

        try:

            results = DeepFace.search(
                img=str(reference_image),
                model_name=MODEL_NAME,
                detector_backend=DETECTOR_BACKEND,
                distance_metric=DISTANCE_METRIC,
                database_type=DATABASE_TYPE,
                connection_details=DATABASE_URI,
                enforce_detection=True,
                align=ALIGN,
                l2_normalize=L2_NORMALIZE,
                normalization=NORMALIZATION,

                # IMPORTANT:
                # Use ANN to avoid the exact-search Vector
                # iteration issue in this setup.
                search_method="ann",

                # Maximum nearest-neighbour candidates
                k=top_k,

                return_type="pandas"
            )

            # One DataFrame is returned for each detected
            # face in the reference photograph.
            for dataframe in results:

                if dataframe is None or dataframe.empty:
                    continue

                for _, row in dataframe.iterrows():

                    image_name = row.get("img_name")

                    if not image_name:
                        continue

                    distance = row.get("distance")

                    if pd.isna(distance):
                        continue

                    distance = float(distance)

                    # Keep the closest match per original
                    # wedding photograph.
                    if (
                        image_name not in matches
                        or distance < matches[image_name]["distance"]
                    ):

                        matches[image_name] = {
                            "distance": distance,
                            "confidence": row.get("confidence"),
                            "reference": reference_image.name
                        }

        except Exception as error:

            print(
                f"Could not process {reference_image.name}: {error}"
            )

            traceback.print_exc()

    if not matches:

        print("\nNo matching photographs found.")
        return

    sorted_matches = sorted(
        matches.items(),
        key=lambda item: item[1]["distance"]
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        RESULTS_DIR / f"{person_name}_results.csv"
    )

    rows = []

    print("\n========== MATCHING PHOTOGRAPHS ==========")

    for rank, (image_name, details) in enumerate(
        sorted_matches,
        start=1
    ):

        print(
            f"{rank:03d}. {image_name} "
            f"| Distance: {details['distance']:.4f}"
        )

        rows.append({
            "person": person_name,
            "image_name": image_name,
            "distance": details["distance"],
            "confidence": details["confidence"],
            "matched_reference": details["reference"]
        })

    pd.DataFrame(rows).to_csv(
        output_file,
        index=False
    )

    print("\n==========================================")
    print(f"Unique photographs: {len(sorted_matches)}")
    print(f"Results saved to: {output_file}")


# =========================================================
# 3. SEARCH ALL REGISTERED PEOPLE
# =========================================================

def search_all_people(top_k=DEFAULT_TOP_K):

    if not PEOPLE_DIR.exists():
        raise FileNotFoundError(PEOPLE_DIR)

    people = sorted(
        path.name
        for path in PEOPLE_DIR.iterdir()
        if path.is_dir()
    )

    if not people:
        print("No registered people found.")
        return

    for person in people:

        print("\n\n===================================")
        print(f"SEARCHING: {person}")
        print("===================================")

        search_person(
            person_name=person,
            top_k=top_k
        )


# =========================================================
# 4. COMMAND LINE INTERFACE
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description="Wedding Chronicle Face Search"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    # Index command
    subparsers.add_parser(
        "index",
        help="Index wedding photographs into pgvector"
    )

    # Search one person
    search_parser = subparsers.add_parser(
        "search",
        help="Search photographs for a registered person"
    )

    search_parser.add_argument(
        "--person",
        required=True,
        help="Registered person's folder name"
    )

    search_parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Maximum nearest-neighbour candidates per query face"
    )

    # Search all people
    all_parser = subparsers.add_parser(
        "search-all",
        help="Search for all registered people"
    )

    all_parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K
    )

    args = parser.parse_args()

    if args.command == "index":

        index_gallery()

    elif args.command == "search":

        search_person(
            person_name=args.person,
            top_k=args.top_k
        )

    elif args.command == "search-all":

        search_all_people(
            top_k=args.top_k
        )


if __name__ == "__main__":
    main()
