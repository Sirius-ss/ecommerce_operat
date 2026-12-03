from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.models import ModelProviderSetting, ModelTarget
from app.services.model_settings import _mask_secret, read_model_settings, update_model_settings


def _session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)()


def test_mask_secret_short_and_long():
    assert _mask_secret(None) == ""
    assert _mask_secret("abc") == "******"
    assert _mask_secret("sk-1234567890") == "sk-...890"
    # 长度超过 16 时保留前 7 位与后 6 位
    assert _mask_secret("sk-" + "x" * 30 + "wxyz") == "sk-xxxx...xxwxyz"


def test_read_masks_api_key():
    db = _session()
    update_model_settings(
        {"text": {"base_url": "https://example.com/v1", "api_key": "sk-secret-key-1234567890", "model": "demo"}},
        db,
    )
    result = read_model_settings(db)
    assert result["text"]["has_api_key"] is True
    assert result["text"]["api_key_masked"] != "sk-secret-key-1234567890"
    assert result["text"]["model"] == "demo"


def test_partial_update_keeps_other_fields():
    db = _session()
    update_model_settings({"text": {"base_url": "https://example.com/v1", "model": "old-model"}}, db)
    update_model_settings({"text": {"model": "new-model"}}, db)
    result = read_model_settings(db)
    assert result["text"]["model"] == "new-model"
    assert result["text"]["base_url"] == "https://example.com/v1"


def test_empty_api_key_does_not_clear_existing():
    db = _session()
    update_model_settings({"text": {"api_key": "sk-first-key"}}, db)
    update_model_settings({"text": {"api_key": ""}}, db)
    assert read_model_settings(db)["text"]["has_api_key"] is True


def test_three_targets_are_separate():
    db = _session()
    update_model_settings({"text": {"model": "text-model"}, "image": {"model": "image-model"}}, db)
    rows = db.scalars(select(ModelProviderSetting)).all()
    assert {row.target for row in rows} == {ModelTarget.TEXT, ModelTarget.IMAGE}
    result = read_model_settings(db)
    assert result["text"]["model"] == "text-model"
    assert result["image"]["model"] == "image-model"


