"""DashScope 千问图像 3.0 文生图异步任务。"""

import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx
from app.core.config import get_settings
from app.models import CreativePlan, CreativePlanType
from app.services.image_generation import (
    ImageGenerationError,
    ImageGenerationNotConfiguredError,
    _download_generated_image,
    _main_image_prompt,
    _sanitize_image_prompt,
)


@dataclass(frozen=True)
class QwenImageSettings:
    api_key: str
    base_url: str
    model: str = "qwen-image-3.0"
    size: str = "1024*1024"
    poll_interval_seconds: float = 5
    poll_max_attempts: int = 60


def get_qwen_image_settings() -> QwenImageSettings:
    """通过项目统一配置读取千问图片参数。"""
    config = get_settings()
    settings = QwenImageSettings(
        api_key=(config.dashscope_api_key or "").strip(),
        base_url=(config.qwen_image_base_url or "").strip(),
        model=config.qwen_image_model.strip(),
        size=config.qwen_image_size,
        poll_interval_seconds=config.qwen_image_poll_interval_seconds,
        poll_max_attempts=config.qwen_image_poll_max_attempts,
    )
    if not settings.api_key or not settings.base_url:
        raise ImageGenerationNotConfiguredError("请设置 DASHSCOPE_API_KEY 和 QWEN_IMAGE_BASE_URL。")
    if not settings.model:
        raise ImageGenerationNotConfiguredError("请设置 QWEN_IMAGE_MODEL。")
    if settings.poll_interval_seconds <= 0 or settings.poll_max_attempts < 1:
        raise ImageGenerationNotConfiguredError("千问图片轮询间隔和次数必须大于零。")
    return settings


def generate_main_image_asset(
    creative_plan: CreativePlan, *, settings: QwenImageSettings | None = None
) -> dict[str, Any]:
    """提交创意方案，轮询结果并保存图片，返回可入库的素材信息。"""
    settings = settings or get_qwen_image_settings()
    if creative_plan.type != CreativePlanType.MAIN_IMAGE:
        raise ImageGenerationError("Only main image plans can generate image assets.")
    prompt = _sanitize_image_prompt(_main_image_prompt(creative_plan))
    task_id = create_qwen_image_task(prompt, settings)
    result = poll_qwen_image_task(task_id, settings)
    image_url = _extract_image_url(result)
    public_path = _download_generated_image(image_url, creative_plan.id)
    return {
        "provider": "qwen", "model": settings.model, "size": settings.size,
        "prompt": prompt, "task_id": task_id, "source_url": image_url,
        "url": public_path, "created_at": int(time.time()),
    }


def create_qwen_image_task(prompt: str, settings: QwenImageSettings) -> str:
    """提交文生图任务并返回 task_id。"""
    if not prompt.strip():
        raise ImageGenerationError("Image prompt must not be empty.")
    payload = {
        "model": settings.model,
        "input": {"messages": [{"role": "user", "content": [{"text": prompt}]}]},
        "parameters": {"size": settings.size, "n": 1},
    }
    data = _request(settings, "POST", "/api/v1/services/aigc/image-generation/generation", json=payload)
    output = data.get("output") or {}
    task_id = output.get("task_id") if isinstance(output, dict) else None
    if not isinstance(task_id, str) or not task_id:
        raise ImageGenerationError("Qwen image response did not contain task_id.")
    return task_id


def poll_qwen_image_task(task_id: str, settings: QwenImageSettings) -> dict[str, Any]:
    """查询任务直到成功、失败或达到轮询次数。"""
    for attempt in range(settings.poll_max_attempts):
        data = _request(settings, "GET", f"/api/v1/tasks/{quote(task_id, safe='')}")
        output = data.get("output") or {}
        status = output.get("task_status") if isinstance(output, dict) else None
        if status == "SUCCEEDED":
            _extract_image_url(data)
            return data
        if status in {"FAILED", "CANCELED", "UNKNOWN"}:
            raise ImageGenerationError(f"Qwen image task {status}: {output.get('code', '')} {output.get('message', '')}")
        if status not in {"PENDING", "RUNNING"}:
            raise ImageGenerationError(f"Unexpected Qwen image task status: {status}")
        if attempt + 1 < settings.poll_max_attempts:
            time.sleep(settings.poll_interval_seconds)
    raise ImageGenerationError(f"Qwen image task timed out; task_id={task_id}")


def _request(settings: QwenImageSettings, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {settings.api_key}"}
    if method == "POST":
        headers["X-DashScope-Async"] = "enable"
    try:
        with httpx.Client(timeout=120) as client:
            response = client.request(method, settings.base_url.rstrip("/") + path, headers=headers, **kwargs)
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPStatusError as exc:
        try:
            error = exc.response.json()
            detail = f"{error.get('code', '')}: {error.get('message', '')}; request_id={error.get('request_id', '')}"
        except (ValueError, AttributeError):
            detail = f"HTTP {exc.response.status_code}"
        raise ImageGenerationError(f"Qwen image request failed: {detail}") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise ImageGenerationError(f"Qwen image request failed: {type(exc).__name__}") from exc
    if not isinstance(data, dict):
        raise ImageGenerationError("Invalid Qwen image response.")
    if data.get("code"):
        raise ImageGenerationError(f"Qwen image request failed: {data.get('code')}: {data.get('message', '')}")
    return data


def _extract_image_url(data: dict[str, Any]) -> str:
    """从 output.choices[].message.content[] 获取图像临时 URL。"""
    output = data.get("output") or {}
    for choice in output.get("choices", []) if isinstance(output, dict) else []:
        for item in (choice.get("message") or {}).get("content", []):
            if isinstance(item.get("image"), str) and item["image"]:
                return item["image"]
    raise ImageGenerationError("Qwen image response did not contain an image URL.")
