from app.services.generation_jobs import run_generation_job


def test_run_generation_job():
    result = run_generation_job(3,"celery-worker")
    assert result is not None
