from app.db.session import SessionLocal
from sqlalchemy import select

from app.models import CreativePlan
from app.services.image_generation_qwen import generate_main_image_asset


def test_generate_main_image_asset():
    with SessionLocal() as db:
        creative_plan = db.scalars(
            select(CreativePlan).where(CreativePlan.id == 1)
        ).first()

        result = generate_main_image_asset(creative_plan)
        assert result is not None