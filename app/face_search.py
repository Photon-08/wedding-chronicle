
import argparse
import json
import traceback

from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from contextlib import contextmanager

import pandas as pd
import psycopg

from deepface import DeepFace
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

from config import DATABASE_URI, STORAGE_BACKEND
from storage import storage_backend


# Enable HEIC support
register_heif_opener()


# =========================================================
# CONFIGURATION
# =========================================================

DATABASE_TYPE = "pgvector"

MODEL_NAME = "Facenet512"
DETECTOR_BACKEND = "retinaface"
DISTANCE_METRIC = "cosine"

ALIGN = True
L2_NORMALIZE = True
NORMALIZATION = "base"

DEFAULT_TOP_K = 100


# Storage prefixes
GALLERY_PREFIX = "uploaded_photos"
PEOPLE_PREFIX = "registered_people"
RESULTS_PREFIX = "face_search_results"

# Persistent indexing manifest
MANIFEST_KEY = "metadata/indexed_photos.json"


SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".heic"
}


RESULT_COLUMNS = [
    "person",
    "image_name",
    "distance",
    "confidence",
    "matched_reference"
]


# PostgreSQL advisory lock identifier
# Prevents overlapping indexing executions
INDEX_LOCK_ID = 821407


# =========================================================
# COMMON UTILITIES
# =========================================================

def validate_configuration():

    if not DATABASE_URI:

        raise RuntimeError(
            "DEEPFACE_POSTGRES_URI is not configured."
        )


def validate_person_name(person_name):

    person_name = " ".join(
        person_name.strip().split()
    )

    if not person_name or len(person_name) > 50:

        raise ValueError("Invalid person name.")

    if not all(
        char.isalnum()
        or char in {" ", "-", "_"}
        for char in person_name
    ):

        raise ValueError("Invalid person name.")

    return person_name


def get_images(prefix):

    """
    List supported photographs from either
    local storage or Google Cloud Storage.
    """

    files = storage_backend.list_files(prefix)

    return sorted(
        key for key in files
        if PurePosixPath(key).suffix.lower()
        in SUPPORTED_EXTENSIONS
    )


def get_image_key(storage_key):

    """
    Convert a full storage key into a persistent
    identifier relative to uploaded_photos/.

    Example:

    uploaded_photos/predicted_images/Neel/abc.jpg

    becomes:

    predicted_images/Neel/abc.jpg
    """

    path = PurePosixPath(storage_key)

    return path.relative_to(
        GALLERY_PREFIX
    ).as_posix()


def get_file_signature(storage_key):

    """
    Local:
        File size and modification timestamp.

    GCS:
        Object generation and size.
    """

    return storage_backend.signature(storage_key)


# =========================================================
# TEMPORARY IMAGE HANDLING
# =========================================================

@contextmanager
def prepare_image(storage_key):

    """
    Download an image into a temporary directory
    for DeepFace processing.

    The directory is automatically removed after
    processing.

    HEIC images are converted to JPEG because
    OpenCV may not support HEIC directly.
    """

    with TemporaryDirectory() as temp_dir:

        filename = PurePosixPath(
            storage_key
        ).name

        local_path = Path(temp_dir) / filename

        storage_backend.download_to_file(
            storage_key,
            local_path
        )

        if local_path.suffix.lower() == ".heic":

            converted_path = (
                Path(temp_dir) / "converted.jpg"
            )

            with Image.open(local_path) as image:

                image = ImageOps.exif_transpose(
                    image
                ).convert("RGB")

                image.save(
                    converted_path,
                    format="JPEG",
                    quality=95
                )

            yield converted_path

        else:

            yield local_path


# =========================================================
# MANIFEST MANAGEMENT
# =========================================================

def load_manifest():

    """
    Load the persistent indexing manifest.
    """

    if not storage_backend.exists(MANIFEST_KEY):

        return {}

    data = storage_backend.download(
        MANIFEST_KEY
    )

    manifest = json.loads(
        data.decode("utf-8")
    )

    if not isinstance(manifest, dict):

        raise ValueError(
            "The indexing manifest is invalid."
        )

    return manifest


def save_manifest(manifest):

    """
    Persist the indexing manifest.

    Local:
        app/metadata/indexed_photos.json

    GCS:
        gs://BUCKET/metadata/indexed_photos.json
    """

    data = json.dumps(
        manifest,
        indent=4,
        ensure_ascii=False
    ).encode("utf-8")

    storage_backend.upload(
        key=MANIFEST_KEY,
        data=data,
        content_type="application/json"
    )


# =========================================================
# INDEXING LOCK
# =========================================================

@contextmanager
def indexing_lock():

    """
    PostgreSQL advisory lock.

    Prevents two indexing processes from running
    simultaneously against the same database.

    The lock is automatically released when the
    PostgreSQL connection closes.
    """

    with psycopg.connect(
        DATABASE_URI,
        autocommit=True
    ) as connection:

        with connection.cursor() as cursor:

            cursor.execute(
                "SELECT pg_try_advisory_lock(%s)",
                (INDEX_LOCK_ID,)
            )

            acquired = cursor.fetchone()[0]

            if not acquired:

                yield False
                return

            try:

                yield True

            finally:

                cursor.execute(
                    "SELECT pg_advisory_unlock(%s)",
                    (INDEX_LOCK_ID,)
                )


# =========================================================
# CSV RESULT MANAGEMENT
# =========================================================

def save_search_results(person_name, rows):

    """
    Save search results as CSV to either
    local storage or GCS.

    Empty results also produce a valid CSV
    containing the expected column headers.
    """

    dataframe = pd.DataFrame(
        rows,
        columns=RESULT_COLUMNS
    )

    csv_data = dataframe.to_csv(
        index=False
    ).encode("utf-8")

    output_key = (
        f"{RESULTS_PREFIX}/"
        f"{person_name}_results.csv"
    )

    storage_backend.upload(
        key=output_key,
        data=csv_data,
        content_type="text/csv"
    )

    return output_key


# =========================================================
# 1. INDEX WEDDING PHOTOGRAPHS
# =========================================================

def index_gallery():

    validate_configuration()

    with indexing_lock() as acquired:

        if not acquired:

            print(
                "Another indexing process is running. "
                "Skipping this execution."
            )

            return {
                "status": "locked",
                "indexed": 0,
                "skipped": 0,
                "failed": 0
            }

        return _index_gallery()


def _index_gallery():

    images = get_images(GALLERY_PREFIX)

    manifest = load_manifest()

    print(
        f"\nStorage backend: {STORAGE_BACKEND}"
    )

    print(
        f"Found {len(images)} photographs."
    )

    indexed_count = 0
    skipped_count = 0
    failed_count = 0

    modified_count = 0

    for index, storage_key in enumerate(
        images,
        start=1
    ):

        image_key = get_image_key(storage_key)

        try:

            signature = get_file_signature(
                storage_key
            )

            # Skip previously indexed photographs
            # that have not changed.

            if manifest.get(image_key) == signature:

                skipped_count += 1

                print(
                    f"[{index}/{len(images)}] "
                    f"Skipped: {image_key}"
                )

                continue

            # Avoid silently inserting new embeddings
            # for a modified object while old embeddings
            # may still exist in PostgreSQL.

            if image_key in manifest:

                modified_count += 1

                print(
                    f"[{index}/{len(images)}] "
                    f"Modified image requires reindexing: "
                    f"{image_key}"
                )

                continue

            print(
                f"[{index}/{len(images)}] "
                f"Indexing: {image_key}"
            )

            with prepare_image(
                storage_key
            ) as local_path:

                result = DeepFace.register(
                    img=str(local_path),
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

            inserted = result.get(
                "inserted",
                0
            )

            # Persist progress after every successful
            # registration.

            manifest[image_key] = signature

            save_manifest(manifest)

            indexed_count += 1

            print(
                f"    Faces inserted: {inserted}"
            )

        except Exception as error:

            failed_count += 1

            print(
                f"    ERROR: {error}"
            )

            traceback.print_exc()

    print(
        "\n========== INDEXING SUMMARY =========="
    )

    print(
        f"New photographs processed : {indexed_count}"
    )

    print(
        f"Already indexed            : {skipped_count}"
    )

    print(
        f"Modified images            : {modified_count}"
    )

    print(
        f"Failed                     : {failed_count}"
    )

    print(
        "======================================"
    )

    return {
        "status": "completed",
        "indexed": indexed_count,
        "skipped": skipped_count,
        "modified": modified_count,
        "failed": failed_count
    }


# =========================================================
# 2. SEARCH FOR ONE REGISTERED PERSON
# =========================================================

def search_person(
    person_name,
    top_k=DEFAULT_TOP_K,
    save_csv=True
):

    validate_configuration()

    person_name = validate_person_name(
        person_name
    )

    if top_k < 1:

        raise ValueError(
            "top_k must be greater than zero."
        )

    person_prefix = (
        f"{PEOPLE_PREFIX}/{person_name}"
    )

    reference_images = get_images(
        person_prefix
    )

    if not reference_images:

        raise FileNotFoundError(
            f"No reference photographs found "
            f"for {person_name}."
        )

    print(
        f"\nSearching for: {person_name}"
    )

    print(
        f"Storage backend: {STORAGE_BACKEND}"
    )

    print(
        f"Reference photographs: "
        f"{len(reference_images)}"
    )

    print(
        f"Maximum candidates per query face: {top_k}"
    )

    matches = {}

    successful_references = 0

    last_error = None

    for reference_key in reference_images:

        reference_name = PurePosixPath(
            reference_key
        ).name

        print(
            f"\nUsing reference: {reference_name}"
        )

        try:

            with prepare_image(
                reference_key
            ) as local_reference:

                results = DeepFace.search(
                    img=str(local_reference),

                    model_name=MODEL_NAME,
                    detector_backend=DETECTOR_BACKEND,

                    distance_metric=DISTANCE_METRIC,

                    database_type=DATABASE_TYPE,
                    connection_details=DATABASE_URI,

                    enforce_detection=True,
                    align=ALIGN,
                    l2_normalize=L2_NORMALIZE,
                    normalization=NORMALIZATION,

                    search_method="ann",

                    k=top_k,

                    return_type="pandas"
                )

            # DeepFace returns a DataFrame for each
            # detected face in the reference photograph.

            if isinstance(results, pd.DataFrame):

                results = [results]

            if results is None:

                results = []

            for dataframe in results:

                if (
                    dataframe is None
                    or dataframe.empty
                ):

                    continue

                for _, row in dataframe.iterrows():

                    image_name = row.get(
                        "img_name"
                    )

                    if (
                        not isinstance(image_name, str)
                        or not image_name
                    ):

                        continue

                    distance = row.get("distance")

                    if pd.isna(distance):

                        continue

                    distance = float(distance)

                    confidence = row.get(
                        "confidence"
                    )

                    # Convert NumPy values into
                    # JSON-compatible Python values.

                    if (
                        confidence is None
                        or pd.isna(confidence)
                    ):

                        confidence = None

                    else:

                        confidence = float(
                            confidence
                        )

                    # Keep only the closest match
                    # for each original photograph.

                    if (
                        image_name not in matches
                        or distance
                        < matches[image_name]["distance"]
                    ):

                        matches[image_name] = {

                            "distance": distance,

                            "confidence": confidence,

                            "reference": reference_name
                        }

            successful_references += 1

        except Exception as error:

            last_error = error

            print(
                f"Could not process "
                f"{reference_name}: {error}"
            )

            traceback.print_exc()

    # Distinguish a failed search from a successful
    # search returning no matching photographs.

    if successful_references == 0:

        raise RuntimeError(
            f"Face search failed for {person_name}."
        ) from last_error

    # Sort photographs by increasing cosine distance.

    sorted_matches = sorted(
        matches.items(),
        key=lambda item: item[1]["distance"]
    )

    rows = []

    print(
        "\n========== MATCHING PHOTOGRAPHS =========="
    )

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

    if not rows:

        print(
            "\nNo matching photographs found."
        )

    print(
        "\n=========================================="
    )

    print(
        f"Unique photographs: {len(rows)}"
    )

    # Keep CSV export for CLI usage.
    # FastAPI can disable this and use rows directly.

    if save_csv:

        output_key = save_search_results(
            person_name,
            rows
        )

        print(
            f"Results saved to: {output_key}"
        )

    return rows


# =========================================================
# 3. DISCOVER REGISTERED PEOPLE
# =========================================================

def get_registered_people():

    """
    Discover registered people from either
    GCS prefixes or local directories.
    """

    reference_keys = get_images(
        PEOPLE_PREFIX
    )

    people = set()

    for reference_key in reference_keys:

        relative_path = PurePosixPath(
            reference_key
        ).relative_to(PEOPLE_PREFIX)

        parts = relative_path.parts

        if len(parts) >= 2:

            people.add(parts[0])

    return sorted(people)


# =========================================================
# 4. SEARCH ALL REGISTERED PEOPLE
# =========================================================

def search_all_people(
    top_k=DEFAULT_TOP_K,
    save_csv=True
):

    validate_configuration()

    people = get_registered_people()

    if not people:

        print(
            "No registered people found."
        )

        return {}

    print(
        f"\nRegistered people: {len(people)}"
    )

    all_results = {}

    failed_people = []

    for person in people:

        print(
            "\n\n==================================="
        )

        print(
            f"SEARCHING: {person}"
        )

        print(
            "==================================="
        )

        try:

            rows = search_person(
                person_name=person,
                top_k=top_k,
                save_csv=save_csv
            )

            all_results[person] = rows

        except Exception as error:

            failed_people.append(person)

            print(
                f"Search failed for {person}: {error}"
            )

            traceback.print_exc()

    print(
        "\n========== SEARCH ALL SUMMARY =========="
    )

    print(
        f"Successful searches : {len(all_results)}"
    )

    print(
        f"Failed searches     : {len(failed_people)}"
    )

    if failed_people:

        print(
            "Failed people:",
            ", ".join(failed_people)
        )

        raise RuntimeError(
            "One or more guest searches failed."
        )

    return all_results


# =========================================================
# 5. COMMAND LINE INTERFACE
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description="Wedding Chronicle Face Search"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    # -----------------------------------------------------
    # Index command
    # -----------------------------------------------------

    subparsers.add_parser(
        "index",
        help="Index wedding photographs into pgvector"
    )

    # -----------------------------------------------------
    # Search one person
    # -----------------------------------------------------

    search_parser = subparsers.add_parser(
        "search",
        help="Search photographs for a registered person"
    )

    search_parser.add_argument(
        "--person",
        required=True,
        help="Registered person's name"
    )

    search_parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Maximum nearest-neighbour candidates"
    )

    search_parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Do not save results as CSV"
    )

    # -----------------------------------------------------
    # Search all people
    # -----------------------------------------------------

    all_parser = subparsers.add_parser(
        "search-all",
        help="Search for all registered people"
    )

    all_parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K
    )

    all_parser.add_argument(
        "--no-csv",
        action="store_true"
    )

    args = parser.parse_args()

    # -----------------------------------------------------
    # Execute the selected command
    # -----------------------------------------------------

    if args.command == "index":

        summary = index_gallery()

        if summary.get("failed", 0) > 0:

            raise SystemExit(1)

        if summary.get("modified", 0) > 0:

            raise SystemExit(1)

    elif args.command == "search":

        search_person(
            person_name=args.person,
            top_k=args.top_k,
            save_csv=not args.no_csv
        )

    elif args.command == "search-all":

        search_all_people(
            top_k=args.top_k,
            save_csv=not args.no_csv
        )


if __name__ == "__main__":

    main()
