"""Search: ordering, top-k, filters, the command line and the real model."""

import base64
import io
import json
import os
import threading
from datetime import date
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import anthropic
import numpy as np
import pytest
from PIL import Image

from photosearch import cli
from photosearch.config import Settings
from photosearch.errors import MissingApiKeyError, RerankError
from photosearch.imaging import thumbnail_path
from photosearch.rerank import rerank
from photosearch.search import Filters, search

from conftest import FakeEncoder


def dated(library, rel_path: str, colour: str, taken: str | None = None) -> None:
    exif = Image.Exif()
    if taken:
        exif.get_ifd(0x8769)[36867] = taken
    library.add(rel_path, colour, exif=exif)


def find(library, top_k: int = 50, **filters) -> list[str]:
    query = FakeEncoder().encode_text("red")
    with library.store() as store:
        return [hit.rel_path for hit in search(store, query, top_k, Filters(**filters))]


@pytest.fixture
def indexed(library):
    dated(library, "červená.jpg", "red", "2023:01:01 00:00:00")
    dated(library, "oranžová.jpg", "orange", "2023:01:31 23:59:59")
    dated(library, "modrá.jpg", "blue", "2023:02:01 00:00:00")
    dated(library, "bez data.jpg", "green")
    library.index()
    return library


def test_best_match_comes_first(indexed):
    assert find(indexed)[:2] == ["červená.jpg", "oranžová.jpg"]


def test_scores_descend_and_paths_are_absolute(indexed):
    with indexed.store() as store:
        hits = search(store, FakeEncoder().encode_text("red"), 50)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert all(h.path.is_absolute() and h.path.is_file() for h in hits)


@pytest.mark.parametrize(("top_k", "expected"), [(0, 0), (2, 2), (4, 4), (99, 4)])
def test_top_k(indexed, top_k, expected):
    assert len(find(indexed, top_k)) == expected


def test_date_range_is_inclusive_and_skips_undated(indexed):
    january = find(indexed, date_from=date(2023, 1, 1), date_to=date(2023, 1, 31))
    assert january == ["červená.jpg", "oranžová.jpg"]
    assert find(indexed, date_from=date(2023, 2, 1), date_to=date(2023, 2, 1)) == ["modrá.jpg"]
    assert "bez data.jpg" not in find(indexed, date_to=date(2030, 1, 1))


@pytest.mark.parametrize("subfolder", ["léto", "léto/"])
def test_subfolder_filter_is_exact(library, subfolder):
    for folder in ("léto", "léto2", "léto u moře", "100%_x"):
        library.add(f"{folder}/{len(folder)}.jpg")
    library.add("léto.jpg")
    library.index()
    assert find(library, subfolder=subfolder) == ["léto/4.jpg"]
    assert find(library, subfolder="100%_x") == ["100%_x/6.jpg"]


def test_empty_index(library):
    library.index()
    assert find(library) == []


def test_command_line(indexed, monkeypatch, capsys):
    class CliEncoder(FakeEncoder):
        device = "cpu"

    monkeypatch.setattr(cli, "app_paths", lambda: indexed.paths)
    monkeypatch.setattr(cli, "load_settings", lambda: Settings(batch_size=2))
    monkeypatch.setattr(cli, "_load_encoder", lambda _model_id: CliEncoder())
    assert cli.main(["search", "red"]) == 1  # nothing remembered yet
    assert cli.main(["index", str(indexed.root), "--rebuild"]) == 0
    assert cli.main(["search", "red", "-k", "1"]) == 0
    assert capsys.readouterr().out.strip().endswith("červená.jpg")


def _model_is_cached(model_id: str) -> bool:
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(model_id, "model.safetensors"), str)


@pytest.mark.model
def test_czech_and_english_agree_with_the_real_model(library):
    model_id = Settings().model_id
    if not os.environ.get("PHOTOSEARCH_MODEL_TESTS") or not _model_is_cached(model_id):
        pytest.skip("set PHOTOSEARCH_MODEL_TESTS=1 with the model downloaded")
    from photosearch.embedder import Embedder
    from photosearch.indexer import index_folder

    for colour in ("red", "green", "blue"):
        library.add(f"{colour}.png", colour, size=(384, 384))
    encoder = Embedder(model_id)
    with library.store() as store:
        index_folder(store, encoder, library.settings, library.paths)
        for czech, english, expected in [
            ("červená barva", "red colour", "red.png"),
            ("zelená barva", "green colour", "green.png"),
            ("modrá barva", "blue colour", "blue.png"),
        ]:
            for query in (czech, english):
                hits = search(store, encoder.encode_text(query), 1)
                assert hits[0].rel_path == expected, query
    assert np.isfinite(hits[0].score)


# --- rerank -----------------------------------------------------------------


class FakeClient:
    """Stands in for anthropic.Anthropic; answers with the given scores."""

    def __init__(self, scores=None, stop_reason="end_turn", text=None, error=None):
        self.requests = []
        answer = text if text is not None else json.dumps(
            {"scores": [{"index": i, "score": s} for i, s in (scores or {}).items()]}
        )
        blocks = [SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=answer)]
        response = SimpleNamespace(stop_reason=stop_reason, content=blocks)

        def create(**request):
            self.requests.append(request)
            if error:
                raise error
            return response

        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))


@pytest.fixture
def red_hits(indexed):
    """All results for "red", best first, from the four-photo library."""
    with indexed.store() as store:
        return search(store, FakeEncoder().encode_text("red"), 10)


def run_rerank(library, hits, client, **settings):
    options = {"anthropic_api_key": "test-key", **settings}
    return rerank(hits, "modrá", Settings(**options), library.paths.thumbnail_dir, client)


def names(results):
    return [result.rel_path for result in results]


def test_rerank_sorts_by_score_and_keeps_ties_in_order(indexed, red_hits):
    client = FakeClient({1: 2, 2: 9, 3: 2, 4: 0})
    ranked = run_rerank(indexed, red_hits, client)

    before = names(red_hits)
    assert names(ranked) == [before[1], before[0], before[2], before[3]]
    assert [r.rerank_score for r in ranked] == [9, 2, 2, 0]
    request = client.requests[0]
    assert request["model"] == "claude-opus-5-5" and request["fallbacks"] == "default"
    content = request["messages"][0]["content"]
    assert sum(block["type"] == "image" for block in content) == 4
    assert "modrá" in content[0]["text"]
    assert "thinking" not in request
    assert not any(name in json.dumps(request) for name in before)  # no file names


def test_rerank_images_carry_no_metadata(library):
    exif = Image.Exif()
    exif[0x0132] = "2023:05:05 10:00:00"
    exif[0x8825] = {1: "N", 2: (50.0, 5.0, 0.0)}  # GPS position
    library.add("gps.jpg", "red", size=(900, 700), exif=exif, xmp=b"<x:xmpmeta>secret</x:xmpmeta>")
    library.add("gps.png", "blue", exif=exif)
    library.index()
    with library.store() as store:
        hits = search(store, FakeEncoder().encode_text("red"), 10)
    client = FakeClient({1: 1, 2: 1})
    run_rerank(library, hits, client)

    content = client.requests[0]["messages"][0]["content"]
    blocks = [block for block in content if block["type"] == "image"]
    assert len(blocks) == 2
    for block in blocks:
        data = base64.standard_b64decode(block["source"]["data"])
        sent = Image.open(io.BytesIO(data))
        assert not dict(sent.getexif())
        assert not {"exif", "xmp"} & set(sent.info)
        assert b"secret" not in data and max(sent.size) <= 768


def test_rerank_only_touches_the_candidates(indexed, red_hits):
    ranked = run_rerank(indexed, red_hits, FakeClient({1: 1, 2: 8}), rerank_candidates=2)
    before = names(red_hits)
    assert names(ranked) == [before[1], before[0], before[2], before[3]]
    assert ranked[2].rerank_score is None


def test_rerank_uses_thumbnails_and_survives_missing_files(indexed, red_hits):
    red_hits[0].path.unlink()  # the thumbnail is still cached
    client = FakeClient({1: 1, 2: 2, 3: 3, 4: 4})
    assert len(run_rerank(indexed, red_hits, client)) == 4

    gone = red_hits[0]
    gone.path.unlink(missing_ok=True)
    thumbnail_path(indexed.paths.thumbnail_dir, gone.sha1).unlink()
    ranked = run_rerank(indexed, red_hits, FakeClient({2: 0, 3: 5, 4: 1}))
    assert names(ranked)[-1] == gone.rel_path


def test_other_models_get_no_fallback_parameters(indexed, red_hits):
    client = FakeClient({1: 1, 2: 1, 3: 1, 4: 1})
    run_rerank(indexed, red_hits, client, rerank_model="claude-haiku-4-5")
    assert "fallbacks" not in client.requests[0] and "betas" not in client.requests[0]
    assert "effort" not in client.requests[0]["output_config"]


@pytest.mark.parametrize(
    "client",
    [
        FakeClient(text="not json"),
        FakeClient(text='{"scores": 5}'),
        FakeClient({1: 5, 2: 5, 3: 5}),  # one score missing
        FakeClient({1: 5, 2: 5, 3: 5, 4: 11}),
        FakeClient({1: 5, 2: 5, 3: 5, 5: 5}),
        FakeClient({1: 5, 2: 5, 3: 5, 4: 5}, stop_reason="refusal"),
        FakeClient(error=anthropic.AnthropicError("boom")),
    ],
)
def test_bad_answers_raise_rerank_error(indexed, red_hits, client):
    with pytest.raises(RerankError):
        run_rerank(indexed, red_hits, client)


def test_missing_key_is_explained(indexed, red_hits, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(MissingApiKeyError, match="ANTHROPIC_API_KEY"):
        rerank(red_hits, "red", Settings(), indexed.paths.thumbnail_dir)


@pytest.mark.parametrize("status", [200, 401])
def test_real_sdk_against_a_local_stub(indexed, red_hits, monkeypatch, status):
    """Checks what actually goes over the wire, without the real API."""
    seen = {}
    answer = {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "stop_reason": "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
        "content": [{"type": "text", "text": json.dumps(
            {"scores": [{"index": i, "score": i} for i in (1, 2, 3, 4)]})}],
    }
    error = {"type": "error", "error": {"type": "authentication_error", "message": "bad key"}}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["beta"] = self.headers.get("anthropic-beta")
            seen["body"] = json.loads(self.rfile.read(int(self.headers["content-length"])))
            body = json.dumps(answer if status == 200 else error).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    try:
        if status == 200:
            ranked = run_rerank(indexed, red_hits, None)
            assert [r.rerank_score for r in ranked] == [4, 3, 2, 1]
            assert "server-side-fallback-2026-07-01" in seen["beta"]
            assert seen["body"]["fallbacks"] == "default"
            assert seen["body"]["output_config"]["format"]["type"] == "json_schema"
        else:
            with pytest.raises(RerankError, match="key was rejected"):
                run_rerank(indexed, red_hits, None)
    finally:
        server.shutdown()
        server.server_close()
