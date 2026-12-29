from unittest.mock import Mock

import pytest

from app import embeddings
from app.config import Settings


@pytest.mark.parametrize("num_gpu", [0, 2, None])
def test_embedding_gpu_configuration(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    num_gpu: int | None,
) -> None:
    configured_settings = settings.model_copy(update={"embedding_num_gpu": num_gpu})

    constructor = Mock()
    monkeypatch.setattr(embeddings, "OllamaEmbeddings", constructor)

    result = embeddings.create_embeddings(configured_settings)

    assert result is constructor.return_value
    constructor.assert_called_once()
    assert constructor.call_args.kwargs["num_gpu"] == num_gpu
