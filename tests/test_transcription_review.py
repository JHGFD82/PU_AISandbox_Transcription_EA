"""Tests for plugins/transcription-ea/plugin.py::_run_transcription_review.

This is a regression test for a bug where plugin.py's run() called
sandbox.process_transcription_review(...), a SandboxProcessor method that
never existed (not a Mixin, not defined anywhere), so every
transcription_review run for Chinese/Japanese/Korean raised AttributeError.
The fix replaced that call with this module-level helper, mirroring the
base transcription plugin's own _run_transcription_review() (see
plugins/transcription/tests/test_transcription_review.py) but extended to
pass kanbun/kanbun_main through to the service.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.errors import CLIError
from src.runtime.plugin_loader import load_plugins
from src.runtime.sandbox_processor import SandboxProcessor

# The plugin folder name has a hyphen ("transcription-ea"), so it can't be
# imported with normal dotted syntax (`import plugins.transcription-ea.plugin`
# is invalid Python). The plugin loader registers it in sys.modules under
# the literal string key "pu_plugin.transcription-ea.plugin" instead — see
# _load_one() in src/runtime/plugin_loader.py.
load_plugins(Path(__file__).resolve().parents[2])
_run_transcription_review = sys.modules["pu_plugin.transcription-ea.plugin"]._run_transcription_review


def _make_sandbox() -> SandboxProcessor:
    """Return a bare SandboxProcessor with transcription_review_service mocked."""
    proc = SandboxProcessor.__new__(SandboxProcessor)
    proc.transcription_review_service = MagicMock()
    return proc


class TestRunTranscriptionReview:

    def test_delegates_to_service_and_prints(self, capsys):
        sandbox = _make_sandbox()
        sandbox.transcription_review_service.review_transcription.return_value = '{"errors": []}'
        _run_transcription_review(sandbox, "some text", "Japanese")
        out = capsys.readouterr().out
        assert '{"errors": []}' in out

    def test_saves_to_output_file(self, tmp_path):
        sandbox = _make_sandbox()
        sandbox.transcription_review_service.review_transcription.return_value = '{"errors": []}'
        out_file = str(tmp_path / "report.json")
        _run_transcription_review(sandbox, "text", "Japanese", output_file=out_file)
        assert (tmp_path / "report.json").read_text() == '{"errors": []}'

    def test_exception_wrapped_as_cli_error(self):
        sandbox = _make_sandbox()
        sandbox.transcription_review_service.review_transcription.side_effect = RuntimeError("API fail")
        with pytest.raises(CLIError, match="Error during transcription review"):
            _run_transcription_review(sandbox, "text", "Japanese")

    def test_kanbun_and_kanbun_main_passed_through_to_service(self):
        sandbox = _make_sandbox()
        sandbox.transcription_review_service.review_transcription.return_value = '{}'
        _run_transcription_review(sandbox, "text", "Japanese", kanbun=True, kanbun_main=False)
        sandbox.transcription_review_service.review_transcription.assert_called_once_with(
            "text", "Japanese", kanbun=True, kanbun_main=False
        )

    def test_kanbun_and_kanbun_main_default_to_false(self):
        sandbox = _make_sandbox()
        sandbox.transcription_review_service.review_transcription.return_value = '{}'
        _run_transcription_review(sandbox, "text", "Japanese")
        sandbox.transcription_review_service.review_transcription.assert_called_once_with(
            "text", "Japanese", kanbun=False, kanbun_main=False
        )


class TestReviewUsesTheModelsItWasToldTo:
    """The same models the base plugin reviews with, not whatever is cheapest.

    This service is the East Asian counterpart of the base plugin's, not a
    different job. It carried no model preference at all, so it fell through to
    the cheapest model in the catalogue — meaning a professor's choice was
    honoured for English and silently ignored for Japanese, Korean and Chinese,
    which is the harder reading of the two.
    """

    def _service_class(self):
        # Already loaded at the top of this module.
        return sys.modules["src.services.transcription_review_service"].TranscriptionReviewService

    def test_it_declares_a_model_preference(self):
        assert self._service_class().model_role is not None

    def test_it_is_the_same_preference_the_base_plugin_uses(self):
        from src.settings import TRANSCRIPTION_REVIEW_ROLE

        assert self._service_class().model_role is TRANSCRIPTION_REVIEW_ROLE

    def test_it_names_models_rather_than_leaving_the_choice_open(self):
        """An empty preference is the same as none: the cheapest wins again."""
        role = self._service_class().model_role
        assert role.models, "the preference names no models, so nothing is preferred"

    def test_english_and_east_asian_review_agree_on_the_models(self):
        """The two are the same job; only the guidance given to them differs."""
        base = sys.modules["src.services.transcription_review_service"]
        from src.settings import TRANSCRIPTION_REVIEW_ROLE

        assert base.TranscriptionReviewService.model_role.models == TRANSCRIPTION_REVIEW_ROLE.models


class TestAnEmptyReview:
    """Nothing back from the model is asked again, not shown as a blank report."""

    @pytest.fixture
    def service(self, monkeypatch):
        module = sys.modules["src.services.transcription_review_service"]
        monkeypatch.setattr("src.services.base_service.resolve_model", lambda **_: "gpt-4o")
        monkeypatch.setattr("src.services.base_service.maybe_sync_model_pricing", lambda m: None)
        monkeypatch.setattr("src.services.base_service.get_model_max_completion_tokens", lambda m, d: d)
        monkeypatch.setattr(module, "get_model_system_role", lambda m: "system")
        # Asking again normally waits a few seconds first; here it need not.
        monkeypatch.setattr("src.services.base_service.RETRY_DELAY_SECONDS", 0)
        tracker = MagicMock()
        tracker.record_usage.return_value = MagicMock(total_cost=0.0)
        return module.TranscriptionReviewService("fake-key", token_tracker=tracker)

    def _replies(self, monkeypatch, service, *replies):
        """Make the model give *replies* in turn: text, or an exception to raise."""
        from types import SimpleNamespace

        sent = []
        queue = iter(replies)

        def model(*args, **kwargs):
            sent.append(args)
            reply = next(queue)
            if isinstance(reply, Exception):
                raise reply
            usage = SimpleNamespace(prompt_tokens=5, completion_tokens=10, total_tokens=15)
            message = SimpleNamespace(content=reply)
            return SimpleNamespace(id="r", model="gpt-4o", usage=usage,
                                   choices=[SimpleNamespace(message=message, finish_reason="stop")])

        monkeypatch.setattr(service, "_create_completion", model)
        return sent

    REPORT = '{"meta": {"language": "Japanese"}, "errors": []}'

    @pytest.mark.parametrize("empty", [None, "", "  \n "], ids=["none", "nothing", "blank"])
    def test_it_is_asked_again(self, monkeypatch, service, empty):
        sent = self._replies(monkeypatch, service, empty, self.REPORT)
        report = service.review_transcription("テキスト", "Japanese")
        assert '"errors": []' in report and '"model": "gpt-4o"' in report
        assert len(sent) == 2

    def test_it_gives_up_saying_why_after_the_last_try(self, monkeypatch, service):
        import src.services.base_service as base

        self._replies(monkeypatch, service, *[""] * base.MAX_RETRIES)
        with pytest.raises(RuntimeError, match="The review came back empty"):
            service.review_transcription("テキスト", "Japanese")

    def test_a_server_that_fails_for_a_moment_is_given_another_try(self, monkeypatch, service):
        """Through the same retry every other service uses; one unguarded call had none."""
        monkeypatch.setattr("src.services.base_service.is_transient_error", lambda e: True)
        sent = self._replies(monkeypatch, service, ConnectionError("502 Bad Gateway"), self.REPORT)
        assert '"errors": []' in service.review_transcription("テキスト", "Japanese")
        assert len(sent) == 2


class TestTheCatalogIsAskedByTheCatalogsName:
    """A model on someone's own endpoint is looked up as ``endpoint:model``.

    The request sends the name the endpoint knows the model by; the catalog
    files what it knows — here, which role the instructions go under — under
    the name ``-m`` takes. Asked by the first, it finds nothing and answers as
    though for an unknown model.
    """

    def test_the_system_role_is_looked_up_with_the_endpoint_in_front(self, monkeypatch):
        from types import SimpleNamespace

        module = sys.modules["src.services.transcription_review_service"]
        monkeypatch.setattr("src.services.base_service.get_model_max_completion_tokens", lambda m, d: d)
        asked = []
        monkeypatch.setattr(module, "get_model_system_role", lambda m: asked.append(m) or "developer")
        tracker = MagicMock()
        tracker.record_usage.return_value = MagicMock(total_cost=0.0)
        service = module.TranscriptionReviewService("fake-key", token_tracker=tracker,
                                                    model="qwen3.8:27b-mlx")
        service._endpoint = SimpleNamespace(api_name="my_macbook_pro")
        sent = []

        def model(*args, **kwargs):
            sent.append(kwargs.get("messages") or args)
            usage = SimpleNamespace(prompt_tokens=5, completion_tokens=10, total_tokens=15)
            message = SimpleNamespace(content='{"errors": []}')
            return SimpleNamespace(id="r", model="qwen3.8:27b-mlx", usage=usage,
                                   choices=[SimpleNamespace(message=message, finish_reason="stop")])

        monkeypatch.setattr(service, "_create_completion", model)
        service.review_transcription("テキスト", "Japanese")
        assert asked == ["my_macbook_pro:qwen3.8:27b-mlx"]
        assert "'role': 'developer'" in str(sent[0])
