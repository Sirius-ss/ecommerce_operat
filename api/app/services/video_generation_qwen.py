"""百炼万相 3.0 视频异步生成。"""

import time
from typing import Any
from urllib.parse import quote

import httpx

from app.core.config import Settings, get_settings
from app.models import CreativePlan, CreativePlanType
from app.services.video_generation import (
    VideoGenerationError,
    VideoGenerationNotConfiguredError,
    _download_generated_video,
    _sanitize_video_prompt,
    _video_prompt,
    _video_workflow,
)


def generate_video_asset(creative_plan: CreativePlan, *, settings: Settings | None = None) -> dict[str, Any]:
    """提交视频任务，轮询结果并保存素材。"""
    settings = settings or get_settings()
    if not settings.qwen_video_api_key or not settings.qwen_video_base_url or not settings.qwen_video_model:
        raise VideoGenerationNotConfiguredError("请设置 QWEN_VIDEO_API_KEY、QWEN_VIDEO_BASE_URL 和 QWEN_VIDEO_MODEL。")
    if settings.qwen_video_poll_interval_seconds <= 0 or settings.qwen_video_poll_max_attempts < 1:
        raise VideoGenerationNotConfiguredError("视频轮询间隔和次数必须大于零。")
    if creative_plan.type != CreativePlanType.VIDEO_SCRIPT:
        raise VideoGenerationError("Only video script plans can generate video assets.")
    prompt = _sanitize_video_prompt(_video_prompt(creative_plan))
    workflow = _video_workflow(creative_plan)
    task_id = create_wan_video_task(prompt, settings, workflow)
    result = poll_wan_video_task(task_id, settings)
    video_url = result["output"].get("video_url")
    if not isinstance(video_url, str) or not video_url:
        raise VideoGenerationError("Wan video response did not contain video_url.")
    return {
        "provider": "qwen", "model": settings.qwen_video_model,
        "size": settings.qwen_video_resolution, "duration": settings.qwen_video_duration,
        "prompt": prompt, "workflow": workflow, "task_id": task_id,
        "source_url": video_url, "url": _download_generated_video(video_url, creative_plan.id),
        "created_at": int(time.time()),
    }


def create_wan_video_task(prompt: str, settings: Settings, workflow: dict[str, Any] | None = None) -> str:
    """向万相提交文本和可选参考图。"""
    if not prompt.strip():
        raise VideoGenerationError("Video prompt must not be empty.")
    images = (workflow or {}).get("reference_images") or []
    if len(images) > 10:
        raise VideoGenerationError("万相最多支持 10 张参考图。")
    input_data: dict[str, Any] = {"prompt": prompt}
    if images:
        input_data["media"] = [{"type": "reference_image", "url": url} for url in images]
    payload = {
        "model": settings.qwen_video_model, "input": input_data,
        "parameters": {"resolution": settings.qwen_video_resolution,
                       "ratio": settings.qwen_video_ratio, "duration": settings.qwen_video_duration},
    }
    data = _request(settings, "POST", "/api/v1/services/aigc/video-generation/video-synthesis", json=payload)
    output = data.get("output") or {}
    task_id = output.get("task_id") if isinstance(output, dict) else None
    if not isinstance(task_id, str) or not task_id:
        raise VideoGenerationError("Wan video response did not contain task_id.")
    return task_id


def poll_wan_video_task(task_id: str, settings: Settings) -> dict[str, Any]:
    """查询任务状态，直到完成、失败或轮询超时。"""
    for attempt in range(settings.qwen_video_poll_max_attempts):
        data = _request(settings, "GET", f"/api/v1/tasks/{quote(task_id, safe='')}")
        output = data.get("output") or {}
        status = output.get("task_status") if isinstance(output, dict) else None
        if status == "SUCCEEDED":
            return data
        if status in {"FAILED", "CANCELED", "UNKNOWN"}:
            raise VideoGenerationError(f"Wan video task {status}: {output.get('code', '')} {output.get('message', '')}")
        if status not in {"PENDING", "RUNNING"}:
            raise VideoGenerationError(f"Unexpected Wan video task status: {status}")
        if attempt + 1 < settings.qwen_video_poll_max_attempts:
            time.sleep(settings.qwen_video_poll_interval_seconds)
    raise VideoGenerationError(f"Wan video task timed out; task_id={task_id}")


def _request(settings: Settings, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {settings.qwen_video_api_key}"}
    if method == "POST":
        headers["X-DashScope-Async"] = "enable"
    try:
        with httpx.Client(timeout=120) as client:
            response = client.request(method, settings.qwen_video_base_url.rstrip("/") + path, headers=headers, **kwargs)
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPStatusError as exc:
        try:
            error = exc.response.json()
            detail = f"{error.get('code', '')}: {error.get('message', '')}; request_id={error.get('request_id', '')}"
        except (ValueError, AttributeError):
            detail = f"HTTP {exc.response.status_code}"
        raise VideoGenerationError(f"Wan video request failed: {detail}") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise VideoGenerationError(f"Wan video request failed: {type(exc).__name__}") from exc
    if not isinstance(data, dict):
        raise VideoGenerationError("Invalid Wan video response.")
    if data.get("code"):
        raise VideoGenerationError(f"Wan video request failed: {data.get('code')}: {data.get('message', '')}")
    return data
