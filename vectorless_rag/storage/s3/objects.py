"""S3 for the Textract parser: the async job's input PDF and the figure crops."""
import logging
import mimetypes
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote
import boto3
from botocore.config import Config as BotoConfig
from ...config import settings

logger = logging.getLogger(__name__)

#: Key prefix for the figures of the document being submitted, set by a host that stores
#: documents of several tenants (``S3_PREFIX/<doc_name>/img`` alone collides when two of them
#: upload a file with the same name). Read on the submitting thread, see ``upload_figures_to_s3``.
figure_prefix: ContextVar[str | None] = ContextVar("vectorless_figure_prefix", default=None)

@lru_cache(maxsize=1)
def get_client():
    """The process-wide boto3 client, built on first use."""
    return boto3.client(
        "s3",
        region_name=settings.s3_region,
        aws_access_key_id=settings.s3_access_key_id,
        aws_secret_access_key=settings.s3_secret_access_key,
        config=BotoConfig(signature_version="s3v4"),
    )

def require_bucket() -> str:
    """The configured bucket, or a clear error instead of a NoneType crash in boto3."""
    if not settings.s3_bucket:
        raise ValueError("S3_BUCKET belum diset — upload ke S3 tidak bisa jalan.")
    return settings.s3_bucket

def upload_fileobj(fileobj, key: str, content_type: str | None = None) -> None:
    get_client().upload_fileobj(
        fileobj,
        require_bucket(),
        key,
        ExtraArgs={"ContentType": content_type or "application/octet-stream"},
    )

def delete_object(key: str) -> None:
    get_client().delete_object(Bucket=require_bucket(), Key=key)

def object_url(key: str) -> str:
    """Public URL of one object. The VLM fetches figures from it directly."""
    return f"https://{require_bucket()}.s3.{settings.s3_region}.amazonaws.com/{quote(key)}"

def figure_key(file_path: str, doc_name: str) -> str:
    """Object key of one figure: ``<figure_prefix>/<img_id>``, by default ``S3_PREFIX/<doc_name>/img/<img_id>``,
    the figure as an asset of its document.

    ``img_id`` is the local file's stem, already unique within a document.
    """
    path = Path(file_path)
    prefix = figure_prefix.get() or f"{settings.s3_prefix.strip('/')}/{doc_name}/img"
    return f"{prefix.rstrip('/')}/{path.stem}{path.suffix.lower() or '.jpg'}"

def upload_figures_to_s3(items: list[dict], doc_name: str, max_workers: int = 5) -> None:
    """Upload every figure of ``doc_name`` in parallel and replace its ``img_path`` with the URL.

    All or nothing: when an upload still fails after boto3's own retries, no
    ``img_path`` is rewritten and the error is raised. The document then fails at
    parse and can be retried, instead of being stored with a local path that is
    gone once the tmp dir is cleaned up.
    """
    if not items:
        return
    def _put(path: str, key: str) -> str:
        try:
            with open(path, "rb") as fh:
                upload_fileobj(fh, key, mimetypes.guess_type(path)[0])
        except Exception as e:
            raise RuntimeError(f"Upload gambar ke S3 gagal: {Path(path).name}") from e
        return object_url(key)
    get_client()
    with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as pool:
        # keys on this thread: worker threads do not inherit ``figure_prefix``
        paths = [item["img_path"] for item in items]
        urls = list(pool.map(_put, paths, [figure_key(path, doc_name) for path in paths]))
    for item, url in zip(items, urls):
        item["img_path"] = url
    logger.info(f"[S3] {len(items)} figure diupload")
