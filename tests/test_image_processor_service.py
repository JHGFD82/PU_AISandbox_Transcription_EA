"""Tests for the East Asian OCR service in src/services/image_processor_service.py."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.runtime.plugin_loader import load_plugins

# Files this plugin's own ImageProcessorService under
# src.services.image_processor_service, in place of the base plugin's.
load_plugins(Path(__file__).resolve().parents[2])
_module = sys.modules["src.services.image_processor_service"]


class TestTheCatalogIsAskedByTheCatalogsName:
    """A model on someone's own endpoint is looked up as ``endpoint:model``.

    The request sends the name the endpoint knows the model by; the catalog
    files what it knows — whether the model reads images, which role the
    instructions go under, how long a reply it can give — under the name
    ``-m`` takes. Asked by the first, it finds nothing, and finding nothing
    reads as "no": a model that reads images would be refused the image.
    """

    @pytest.fixture
    def service(self):
        service = _module.ImageProcessorService("fake-key", token_tracker=SimpleNamespace(),
                                                model="qwen3.8:27b-mlx")
        service._endpoint = SimpleNamespace(api_name="my_macbook_pro")
        return service

    def test_whether_it_reads_images_is_asked_with_the_endpoint_in_front(self, monkeypatch, service):
        asked = []
        monkeypatch.setattr(_module, "model_supports_vision", lambda m: asked.append(m) or False)
        monkeypatch.setattr(_module, "get_vision_capable_models", lambda: [])
        with pytest.raises(ValueError, match="my_macbook_pro:qwen3.8:27b-mlx"):
            service.process_image_ocr("page.png", "Japanese")
        assert asked == ["my_macbook_pro:qwen3.8:27b-mlx"]

    def test_the_role_and_reply_length_are_asked_with_the_endpoint_in_front(self, monkeypatch, service):
        asked = []
        monkeypatch.setattr(_module, "model_supports_vision", lambda m: True)
        monkeypatch.setattr(service.image_processor, "local_image_to_data_url", lambda p: "data:")
        monkeypatch.setattr(_module, "get_model_system_role",
                            lambda m: asked.append(("role", m)) or "system")

        def max_tokens(m, default):
            asked.append(("max_tokens", m))
            raise RuntimeError("stop here")

        monkeypatch.setattr(_module, "get_model_max_completion_tokens", max_tokens)
        with pytest.raises(RuntimeError, match="stop here"):
            service.process_image_ocr("page.png", "Japanese")
        assert asked == [("role", "my_macbook_pro:qwen3.8:27b-mlx"),
                         ("max_tokens", "my_macbook_pro:qwen3.8:27b-mlx")]
