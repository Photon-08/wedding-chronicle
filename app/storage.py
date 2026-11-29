
from pathlib import Path, PurePosixPath
from google.cloud import storage

from config import BASE_DIR, STORAGE_BACKEND, GCS_BUCKET


class Storage:

    def __init__(self):

        self.backend = STORAGE_BACKEND

        if self.backend not in {"local", "gcs"}:
            raise ValueError("Invalid storage backend")

        if self.backend == "gcs":

            if not GCS_BUCKET:
                raise ValueError("GCS_BUCKET is not configured")

            self.client = storage.Client()
            self.bucket = self.client.bucket(GCS_BUCKET)

    def validate_key(self, key):

        path = PurePosixPath(key)

        if (
            not key
            or path.is_absolute()
            or ".." in path.parts
            or "\\" in key
        ):
            raise ValueError("Invalid storage key")

        return key

    def local_path(self, key):

        key = self.validate_key(key)
        path = (BASE_DIR / key).resolve()

        path.relative_to(BASE_DIR.resolve())

        return path

    def upload(
        self,
        key,
        data,
        content_type="application/octet-stream",
        create_only=False
    ):

        key = self.validate_key(key)

        if self.backend == "gcs":

            blob = self.bucket.blob(key)

            kwargs = {}

            if create_only:
                kwargs["if_generation_match"] = 0

            blob.upload_from_string(
                data,
                content_type=content_type,
                **kwargs
            )

        else:

            path = self.local_path(key)
            path.parent.mkdir(parents=True, exist_ok=True)

            mode = "xb" if create_only else "wb"

            with path.open(mode) as f:
                f.write(data)

        return key

    def download(self, key):

        key = self.validate_key(key)

        if self.backend == "gcs":
            return self.bucket.blob(key).download_as_bytes()

        return self.local_path(key).read_bytes()

    def exists(self, key):

        key = self.validate_key(key)

        if self.backend == "gcs":
            return self.bucket.blob(key).exists()

        return self.local_path(key).is_file()

    def list_files(self, prefix):

        prefix = self.validate_key(prefix)

        if self.backend == "gcs":

            return [
                blob.name
                for blob in self.client.list_blobs(
                    GCS_BUCKET,
                    prefix=prefix.rstrip("/") + "/"
                )
                if not blob.name.endswith("/")
            ]

        folder = self.local_path(prefix)

        if not folder.exists():
            return []

        return [
            path.relative_to(BASE_DIR).as_posix()
            for path in folder.rglob("*")
            if path.is_file()
        ]

    def download_to_file(self, key, destination):

        key = self.validate_key(key)
        destination = Path(destination)

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if self.backend == "gcs":

            self.bucket.blob(key).download_to_filename(
                str(destination)
            )

        else:

            destination.write_bytes(
                self.download(key)
            )

    def signature(self, key):

        key = self.validate_key(key)

        if self.backend == "gcs":

            blob = self.bucket.blob(key)
            blob.reload()

            return {
                "generation": str(blob.generation),
                "size": blob.size
            }

        stat = self.local_path(key).stat()

        return {
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns
        }

    def delete(self, key):

        key = self.validate_key(key)

        if self.backend == "gcs":
            self.bucket.blob(key).delete()

        else:
            self.local_path(key).unlink(missing_ok=True)


storage_backend = Storage()
