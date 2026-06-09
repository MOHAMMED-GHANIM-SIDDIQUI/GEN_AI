import pytest

from image_captioning_prototype.captioner import assert_artifacts_available, missing_artifacts


def test_missing_artifacts_are_reported_for_prototype_repo():
    missing = set(missing_artifacts())

    assert {"model.keras", "feature_extractor.keras", "tokenizer.pkl"}.issubset(missing)


def test_assert_artifacts_available_raises_clear_error():
    with pytest.raises(FileNotFoundError, match="Missing model artifact"):
        assert_artifacts_available()
