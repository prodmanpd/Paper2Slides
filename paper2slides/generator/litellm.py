"""Image generation through the LiteLLM SDK or a LiteLLM proxy."""

import base64
import logging
import time
from io import BytesIO
from typing import Optional
from urllib.parse import urlsplit

import requests
from PIL import Image

MAX_ATTEMPTS = 3
RETRY_DELAY = 2  # seconds, multiplied by the attempt number

logger = logging.getLogger(__name__)


def _image_mime(content: bytes) -> str:
    """Providers return PNG, JPEG or WebP, often without saying which."""
    try:
        with Image.open(BytesIO(content), formats=["PNG", "JPEG", "WEBP"]) as image:
            mime = Image.MIME[image.format]
            image.verify()
    except (OSError, SyntaxError, ValueError) as exc:
        raise RuntimeError("LiteLLM returned an invalid image") from exc
    return mime


def _download(url: str) -> bytes:
    """Fetch a result URL without forwarding the API key."""
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
        raise RuntimeError("LiteLLM returned an invalid image URL")
    try:
        response = requests.get(url, timeout=120, allow_redirects=False)
    except requests.RequestException:
        # Signed result URLs can contain credentials.
        raise RuntimeError("LiteLLM image download failed") from None
    if response.status_code != 200:
        raise RuntimeError(f"LiteLLM image download failed (HTTP {response.status_code})")
    return response.content


def _references(reference_images: list[dict]) -> tuple[list[BytesIO], str]:
    """Edit endpoints take files, so figure labels move into the prompt in file order.

    BytesIO is the one file type every LiteLLM edit provider reads; Gemini and
    Vertex reject (name, bytes, mime) tuples.
    """
    files, labels = [], []
    for image in reference_images:
        if not (image.get("base64") and image.get("mime_type")):
            continue
        fig_id = image.get("figure_id", "Figure")
        caption = image.get("caption", "")
        files.append(BytesIO(base64.b64decode(image["base64"])))
        labels.append(f"Image {len(files)} is [{fig_id}]: {caption}" if caption else f"Image {len(files)} is [{fig_id}]")
    return files, "\n".join(labels)


def generate_image(
    model: str,
    prompt: str,
    reference_images: list[dict],
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    size: Optional[str] = None,
) -> tuple[bytes, str]:
    """Create one image, or edit the reference figures into one, and return its bytes."""
    import litellm

    if not model:
        raise ValueError("Set IMAGE_GEN_MODEL for LiteLLM, e.g. gemini/gemini-2.5-flash-image")

    files, labels = _references(reference_images)
    kwargs = {"model": model, "prompt": f"{prompt}\n\n{labels}" if labels else prompt, "drop_params": True}
    if api_key:
        kwargs["api_key"] = api_key
    if api_base:
        kwargs["api_base"] = api_base
    if size:
        kwargs["size"] = size
    if files:
        call, kwargs["image"] = litellm.image_edit, files
    else:
        call = litellm.image_generation

    transient = (
        litellm.APIConnectionError,
        litellm.Timeout,
        litellm.RateLimitError,
        litellm.InternalServerError,
        litellm.ServiceUnavailableError,
    )
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            logger.info(f"Calling LiteLLM {call.__name__} (attempt {attempt}/{MAX_ATTEMPTS})...")
            response = call(**kwargs)
            break
        except transient as exc:
            # LiteLLM's num_retries covers completion calls only. Image edits and
            # non-OpenAI image providers have no other retry path.
            if attempt == MAX_ATTEMPTS:
                raise
            logger.warning(f"Transient LiteLLM error, retrying: {exc}")
            time.sleep(RETRY_DELAY * attempt)

    if not response.data:
        raise RuntimeError("LiteLLM returned no image")
    image = response.data[0]
    if image.b64_json:
        content = base64.b64decode(image.b64_json)
    elif image.url:
        content = _download(image.url)
    else:
        raise RuntimeError("LiteLLM returned neither image data nor an image URL")
    logger.info("Image generation successful (LiteLLM)")
    return content, _image_mime(content)
