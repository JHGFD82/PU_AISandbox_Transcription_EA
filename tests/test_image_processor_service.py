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
        with pytest.raises(ValueError, match="my_macbook_pro:qwen3.8:27b-mlx"):
            service.process_image_ocr("page.png", "Japanese")
        assert asked == ["my_macbook_pro:qwen3.8:27b-mlx"]

    def test_the_role_and_reply_length_are_asked_with_the_endpoint_in_front(self, monkeypatch, service):
        asked = []
        monkeypatch.setattr(_module, "model_supports_vision", lambda m: True)
        monkeypatch.setattr(service.image_processor, "is_blank_image", lambda p: False)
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


class TestWhatTheBasePluginsServiceAlsoDoes:
    """This copy replaces the base plugin's for every language, English
    included, so what that one does for a page this one must do too."""

    @pytest.fixture
    def service(self, monkeypatch):
        monkeypatch.setattr(_module, "model_supports_vision", lambda m: True)
        return _module.ImageProcessorService("fake-key", token_tracker=SimpleNamespace(),
                                             model="gpt-4o")

    def test_a_blank_page_costs_nothing(self, monkeypatch, service):
        monkeypatch.setattr(service.image_processor, "is_blank_image", lambda p: True)
        monkeypatch.setattr(service, "_call_ocr_api",
                            lambda *a: pytest.fail("the model was asked about a blank page"))
        assert service.process_image_ocr("blank.png", "Japanese") == ""

    def test_a_model_that_cannot_read_images_is_refused_with_what_to_do(
            self, monkeypatch, service):
        monkeypatch.setattr(_module, "model_supports_vision", lambda m: False)
        monkeypatch.setattr(_module, "cannot_read_images_message",
                            lambda m: f"the base plugin's words about {m}")
        with pytest.raises(ValueError, match="the base plugin's words about gpt-4o"):
            service.process_image_ocr("page.png", "Japanese")
