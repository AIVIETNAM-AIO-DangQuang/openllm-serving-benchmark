"""Model metadata and non-sensitive serving configuration route (GET /model)."""

from __future__ import annotations

from typing import cast

from fastapi import APIRouter, Request

from src.gateway.schemas import ModelProfileResponse
from src.inference.base import InferenceClient

router = APIRouter(tags=["model"])


@router.get("/model", response_model=ModelProfileResponse)
async def get_model_profile(request: Request) -> ModelProfileResponse:
    """Return live model status, cold-start load time, and non-sensitive serving config."""
    client = cast(InferenceClient, request.app.state.inference_client)
    profile = await client.get_model_profile()
    return ModelProfileResponse(
        model_id=profile.model_id,
        model_revision=profile.model_revision,
        status=profile.status,
        model_load_time_seconds=profile.model_load_time_seconds,
        gpu_device=profile.gpu_device,
        serving_config=profile.serving_config,
    )
