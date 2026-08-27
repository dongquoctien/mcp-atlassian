"""Shared media type detection and attachment download utilities."""

import base64
import logging
import mimetypes
from collections.abc import Callable

logger = logging.getLogger(__name__)

# Maximum attachment size for inline download (50 MB).
# Used by both Jira and Confluence server tools to gate in-memory transfers.
ATTACHMENT_MAX_BYTES: int = 50 * 1024 * 1024

_IMAGE_MIME_TYPES = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/gif",
        "image/webp",
        "image/svg+xml",
        "image/bmp",
    }
)

# MIME types that carry no reliable information about the actual file type,
# so detection falls back to the filename extension. "multipart/form-data" is
# what Jira Service Management reports for attachments uploaded through the
# customer portal, which is the usual source of screenshots on support tickets.
_AMBIGUOUS_MIME_TYPES = frozenset(
    {
        "application/octet-stream",
        "application/binary",
        "multipart/form-data",
    }
)

_IMAGE_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp"}
)


def is_image_attachment(
    media_type: str | None, filename: str | None
) -> tuple[bool, str]:
    """Detect whether an attachment is an image.

    Uses two-tier detection: explicit MIME type check, then filename
    extension fallback for ambiguous or missing MIME types.

    Args:
        media_type: The MIME type reported by the API.
        filename: The attachment filename.

    Returns:
        Tuple of (is_image, resolved_mime_type).
    """
    if media_type and media_type in _IMAGE_MIME_TYPES:
        return True, media_type

    if (media_type in _AMBIGUOUS_MIME_TYPES or media_type is None) and filename:
        ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if ext in _IMAGE_EXTENSIONS:
            guessed = mimetypes.guess_type(filename)[0] or "image/png"
            return True, guessed

    return False, media_type or "application/octet-stream"


def fetch_and_encode_attachment(
    fetch_fn: Callable[[str], bytes | None],
    url: str,
    filename: str,
    mime_type: str | None = None,
    max_bytes: int = ATTACHMENT_MAX_BYTES,
) -> tuple[str | None, str | None, int]:
    """Fetch and base64-encode an attachment.

    Handles size-limit checks, fetching, encoding, and MIME type
    resolution in one place.

    Args:
        fetch_fn: Callable that takes a URL and returns raw bytes,
            or None on failure.
        url: The URL to fetch the attachment from.
        filename: The filename for MIME type detection fallback.
        mime_type: Explicit MIME type. When None the type is guessed
            from *filename* with ``application/octet-stream`` as the
            fallback.
        max_bytes: Maximum allowed file size in bytes.

    Returns:
        A 3-tuple ``(base64_data, resolved_mime_type, fetched_bytes)``.

        On success all three fields are populated.  On failure the
        first two are ``None`` and *fetched_bytes* distinguishes
        the failure mode:

        * ``fetched_bytes == 0`` -- fetch returned ``None`` or
          raised an exception.
        * ``fetched_bytes > 0``  -- downloaded data exceeded
          *max_bytes* (the actual size is returned so callers can
          report it).
    """
    try:
        data_bytes = fetch_fn(url)
    except Exception:
        logger.warning(
            "Failed to fetch attachment '%s' from %s",
            filename,
            url,
            exc_info=True,
        )
        return None, None, 0

    if data_bytes is None:
        logger.warning(
            "Fetch returned None for attachment '%s'",
            filename,
        )
        return None, None, 0

    actual_size = len(data_bytes)

    if actual_size > max_bytes:
        logger.warning(
            "Attachment '%s' fetched size %d exceeds limit %d",
            filename,
            actual_size,
            max_bytes,
        )
        return None, None, actual_size

    encoded = base64.b64encode(data_bytes).decode("ascii")

    if mime_type is None:
        mime_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"

    return encoded, mime_type, actual_size


def read_image_dimensions(data: bytes) -> tuple[int, int] | None:
    """Read the pixel dimensions from an image file header.

    Parses PNG, GIF, JPEG, BMP and WebP headers directly so that no imaging
    dependency (Pillow) is required. SVG is intentionally unsupported: it has
    no reliable intrinsic pixel size.

    Args:
        data: The leading bytes of an image file. A few hundred bytes are
            enough for every format except JPEG, which may need more because
            its size lives in a segment that can appear late in the file.

    Returns:
        A ``(width, height)`` tuple, or None when the format is unsupported
        or the header is truncated/malformed.
    """
    if len(data) < 16:
        return None

    try:
        # --- PNG: 8-byte signature, then IHDR with width/height as uint32 ---
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            if len(data) < 24 or data[12:16] != b"IHDR":
                return None
            width = int.from_bytes(data[16:20], "big")
            height = int.from_bytes(data[20:24], "big")
            return (width, height)

        # --- GIF: dimensions are little-endian uint16 at offset 6 ---
        if data.startswith((b"GIF87a", b"GIF89a")):
            width = int.from_bytes(data[6:8], "little")
            height = int.from_bytes(data[8:10], "little")
            return (width, height)

        # --- BMP: little-endian int32 at offset 18 ---
        if data.startswith(b"BM"):
            if len(data) < 26:
                return None
            width = int.from_bytes(data[18:22], "little", signed=True)
            height = int.from_bytes(data[22:26], "little", signed=True)
            # Height is negative for top-down bitmaps.
            return (width, abs(height))

        # --- WebP: RIFF container, three possible chunk layouts ---
        if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
            chunk = data[12:16]
            if chunk == b"VP8 " and len(data) >= 30:
                # Lossy: 14-bit dimensions after the 3-byte start code.
                width = int.from_bytes(data[26:28], "little") & 0x3FFF
                height = int.from_bytes(data[28:30], "little") & 0x3FFF
                return (width, height)
            if chunk == b"VP8L" and len(data) >= 25:
                # Lossless: 14-bit dimensions packed into 4 bytes, minus one.
                bits = int.from_bytes(data[21:25], "little")
                width = (bits & 0x3FFF) + 1
                height = ((bits >> 14) & 0x3FFF) + 1
                return (width, height)
            if chunk == b"VP8X" and len(data) >= 30:
                # Extended: 24-bit canvas size, stored minus one.
                width = int.from_bytes(data[24:27], "little") + 1
                height = int.from_bytes(data[27:30], "little") + 1
                return (width, height)
            return None

        # --- JPEG: walk the segment chain to a SOF marker ---
        if data.startswith(b"\xff\xd8"):
            offset = 2
            end = len(data)
            while offset + 9 < end:
                if data[offset] != 0xFF:
                    offset += 1
                    continue
                marker = data[offset + 1]
                # Standalone markers carry no length payload.
                if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
                    offset += 2
                    continue
                length = int.from_bytes(data[offset + 2 : offset + 4], "big")
                if length < 2:
                    return None
                # SOF0-SOF15, excluding DHT/JPG/DAC which share the range.
                if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                    height = int.from_bytes(data[offset + 5 : offset + 7], "big")
                    width = int.from_bytes(data[offset + 7 : offset + 9], "big")
                    return (width, height)
                offset += 2 + length
            return None
    except (IndexError, ValueError):
        return None

    return None
