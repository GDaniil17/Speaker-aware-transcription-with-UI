"""Shared test setup."""

import os

# Tests never talk to the Hugging Face Hub: lookups such as download sizes fail
# fast and the code under test takes its offline path.
os.environ["HF_HUB_OFFLINE"] = "1"


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_model_caches():
    """Each test loads its own (often fake) models instead of an earlier test's."""
    from speaker_transcribe import diarization
    from speaker_transcribe.engines import common

    diarization._PIPELINES.clear()
    common._MODEL_CACHE.clear()
    yield
    diarization._PIPELINES.clear()
    common._MODEL_CACHE.clear()
