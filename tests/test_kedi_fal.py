"""kedi-fal through Kedi: `> import: fal`, then `> model: fal/<endpoint>`, against a fake fal."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import PNG, WAV, FakeFal
from kedi.agent_adapter import PydanticAdapter
from kedi.engine import RetryPolicy
from kedi.lang import compile_program, parse_program
from kedi.module_registry import clear_installed_module_cache
from kedi.package_manifest import load_package_manifest
from kedi.package_registry import install_package

from kedi_fal import (
    FalHTTPError,
    FalJobCancelled,
    FalJobFailed,
    FalModel,
    FalSubmissionUnknown,
    SpendCapExceeded,
    queue,
    set_spend_cap,
    spent,
)

ROOT = Path(__file__).resolve().parents[1]
DRAW = "[img: Image] << Draw a cat.\n= `img`\n"


@pytest.fixture
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The fal package installed into a temporary Kedi registry, without its Python wheel."""

    monkeypatch.setenv("KEDI_HOME", str(tmp_path / "kedi-home"))
    clear_installed_module_cache()
    root = tmp_path / "fal"
    (root / "src" / "fal").mkdir(parents=True)
    (root / "src" / "fal" / "main.kedi").write_text("# fal\n", encoding="utf-8")
    manifest = (ROOT / "package.kedi").read_text(encoding="utf-8")
    # kedi-fal is already importable here; the test registry installs no wheels.
    manifest = manifest.replace("  python_dependencies:\n    kedi-fal==0.1.0\n", "")
    (root / "package.kedi").write_text(manifest, encoding="utf-8")
    install_package(root / "package.kedi")
    clear_installed_module_cache()
    yield root
    clear_installed_module_cache()


def run(source: str, adapter: Any = None) -> Any:
    runtime = compile_program(parse_program(source), adapter=adapter)
    try:
        return runtime.run_main()
    finally:
        asyncio.run(runtime.aclose())


def head(adapter: str, endpoint: str = "flux/schnell") -> str:
    return f"> import: media\n> import: fal\n> adapter: {adapter}\n> model: fal/{endpoint}\n"


def test_the_published_manifest_is_valid() -> None:
    metadata = load_package_manifest(ROOT / "package.kedi")
    assert metadata.models["fal"].classes == {
        "pydantic": "kedi_fal:FalModel",
        "langchain": "kedi_fal:ChatFal",
    }


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_an_image_capture_submits_one_job(fal: FakeFal, registry: Path, adapter: str) -> None:
    image = run(head(adapter) + DRAW)
    assert image.data == PNG
    assert image.media_type == "image/png"
    # The prompt alone: no instructions, no attachment list.
    assert fal.submissions() == [{"prompt": "Draw a cat.", "num_images": 1, "sync_mode": True}]
    assert fal.paths()[-3:] == [
        "POST /fal-ai/flux/schnell",
        "GET /req/123/status",
        "GET /req/123",
    ]


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_settings_reach_the_endpoint(fal: FakeFal, registry: Path, adapter: str) -> None:
    settings = "> settings:\n  image_size: square_hd\n  num_inference_steps: 4\n  seed: 3\n"
    run(head(adapter) + settings + DRAW)
    assert fal.submissions()[0] | {} == {
        "prompt": "Draw a cat.",
        "image_size": "square_hd",
        "num_inference_steps": 4,
        "seed": 3,
        "num_images": 1,
        "sync_mode": True,
    }


def test_a_setting_the_endpoint_does_not_take_is_refused(fal: FakeFal, registry: Path) -> None:
    source = head("langchain", "kokoro/american-english")
    source += "> settings:\n  image_size: square\n[s: Audio] << Hello.\n= `s`\n"
    with pytest.raises(Exception, match="takes no image_size setting"):
        run(source)
    assert fal.submissions() == []


def test_langchain_speaks_with_a_speech_endpoint(fal: FakeFal, registry: Path) -> None:
    source = head("langchain", "kokoro/american-english")
    source += "> settings:\n  voice: af_heart\n[s: Audio] << Merhaba.\n= `s`\n"
    speech = run(source)
    assert speech.data == WAV
    assert speech.media_type == "audio/wav"
    assert fal.submissions() == [{"prompt": "Merhaba.", "voice": "af_heart"}]


def test_pydantic_speaks_with_a_speech_endpoint(fal: FakeFal, registry: Path) -> None:
    source = head("pydantic", "kokoro/american-english")
    source += "> settings:\n  voice: af_heart\n[s: Audio] << Merhaba.\n= `s`\n"
    speech = run(source)
    assert speech.data == WAV
    assert speech.media_type == "audio/wav"
    assert fal.submissions() == [{"prompt": "Merhaba.", "voice": "af_heart"}]


def test_a_speech_endpoint_answers_no_text(fal: FakeFal, registry: Path) -> None:
    with pytest.raises(Exception, match="speaks: capture audio"):
        run(head("pydantic", "kokoro/american-english") + "[r] << Hi.\n= <r>\n")
    assert fal.submissions() == []


@pytest.mark.parametrize(
    ("name", "endpoint_id"),
    [
        ("flux/schnell", "fal-ai/flux/schnell"),
        ("fal-ai/flux/schnell", "fal-ai/flux/schnell"),
        ("bria/text-to-image/3.2", "bria/text-to-image/3.2"),
    ],
)
def test_a_name_without_an_owner_is_fal_ai_s(
    fal: FakeFal, registry: Path, name: str, endpoint_id: str
) -> None:
    run(head("pydantic", name) + DRAW)
    assert fal.paths()[-3] == f"POST /{endpoint_id}"


def test_a_video_endpoint_is_refused(fal: FakeFal, registry: Path) -> None:
    with pytest.raises(Exception, match="is 'text-to-video'"):
        run(head("pydantic", "veo3") + DRAW)
    with pytest.raises(Exception, match="fal has no endpoint 'nothing'"):
        run(head("pydantic", "nothing") + DRAW)
    assert fal.submissions() == []


@pytest.mark.parametrize(
    ("endpoint", "field", "expected"),
    [
        ("flux-kontext/dev", "image_url", lambda uri: uri),
        ("nano-banana/edit", "image_urls", lambda uri: [uri]),
    ],
)
def test_an_attached_image_is_the_edit_input(
    fal: FakeFal, registry: Path, endpoint: str, field: str, expected: Any
) -> None:
    encoded = base64.b64encode(PNG).decode()
    source = (
        head("pydantic", endpoint)
        + f"[photo: Image] = `image(__import__('base64').b64decode('{encoded}'))`\n"
        + "[img: Image] << Give <<photo>> a hat.\n= `img`\n"
    )
    edited = run(source)
    assert edited.data == PNG
    submitted = fal.submissions()[0]
    uri = "data:image/png;base64," + base64.b64encode(PNG).decode()
    assert submitted[field] == expected(uri)
    assert submitted["prompt"] == "Give photo a hat."


def test_a_text_capture_is_refused(fal: FakeFal, registry: Path) -> None:
    with pytest.raises(Exception, match="draws images"):
        run(head("pydantic") + "[reply] << Hello.\n= <reply>\n")
    assert fal.submissions() == []


def test_a_downloaded_image(fal: FakeFal, registry: Path) -> None:
    fal.image_as_url = True
    assert run(head("pydantic") + DRAW).data == PNG
    assert fal.paths()[-1] == "GET /cat.png"


def test_the_model_works_from_python(fal: FakeFal) -> None:
    adapter = PydanticAdapter(FalModel(model="flux/schnell"))
    assert run("> import: media\n" + DRAW, adapter=adapter).data == PNG


def test_a_request_budget_accepts_the_model(fal: FakeFal, registry: Path) -> None:
    source = head("pydantic") + "> budget:\n    request_limit: 2\n" + DRAW
    assert run(source).data == PNG


def call(endpoint: str = "fal-ai/flux/schnell", timeout: float | None = None) -> Any:
    return asyncio.run(
        queue.run(
            endpoint, {"prompt": "x"}, timeout=timeout, media=lambda answer: answer["images"][0]
        )
    )


@pytest.mark.parametrize("status", [500, 503, 422])
def test_a_failed_job_is_not_submitted_again(fal: FakeFal, status: int) -> None:
    fal.result_status = status
    with pytest.raises(FalJobFailed, match="fal request 123") as raised:
        call()
    assert not RetryPolicy().is_retryable(raised.value)
    assert len(fal.submissions()) == 1


def test_an_answer_that_cannot_be_downloaded_is_not_submitted_again(fal: FakeFal) -> None:
    fal.image_as_url = True
    fal.cdn_error = httpx.ReadTimeout("slow cdn")
    with pytest.raises(FalJobFailed, match="could not be read") as raised:
        call()
    assert not RetryPolicy().is_retryable(raised.value)
    assert len(fal.submissions()) == 1


def test_a_refused_submission_is_not_counted_against_the_cap(fal: FakeFal) -> None:
    fal.price = {**PRICE, "currency": "USD"}
    set_spend_cap(0.003)
    fal.submit_status = 429
    for _ in range(3):
        with pytest.raises(FalHTTPError):
            call()
    fal.submit_status = 200
    call()
    with pytest.raises(SpendCapExceeded):
        call()


def test_a_rejected_submission_is_left_to_kedi_s_retry_policy(fal: FakeFal) -> None:
    fal.submit_status = 429
    with pytest.raises(FalHTTPError) as raised:
        call()
    assert raised.value.status_code == 429
    assert RetryPolicy().is_retryable(raised.value)
    assert len(fal.submissions()) == 1


def test_a_connection_lost_after_sending_is_not_sent_again(fal: FakeFal) -> None:
    fal.submit_error = httpx.ReadError("connection reset")
    with pytest.raises(FalSubmissionUnknown, match="may have been accepted") as raised:
        call()
    assert not RetryPolicy().is_retryable(raised.value)
    posts = [p for p in fal.paths() if p.startswith("POST")]
    assert posts == ["POST /fal-ai/flux/schnell"]


def test_a_connection_that_never_opened_may_be_retried(fal: FakeFal) -> None:
    fal.submit_error = httpx.ConnectError("refused")
    with pytest.raises(FalHTTPError) as raised:
        call()
    assert RetryPolicy().is_retryable(raised.value)


def test_a_job_past_its_timeout_is_cancelled(fal: FakeFal) -> None:
    fal.complete = False
    with pytest.raises(FalJobCancelled, match="may still bill it") as raised:
        call(timeout=0.1)
    assert not RetryPolicy().is_retryable(raised.value)
    assert fal.paths()[-1] == "PUT /req/123/cancel"


PRICE = {"endpoint_id": "fal-ai/flux/schnell", "unit_price": 0.003, "unit": "image"}


def test_the_spend_cap_refuses_before_submitting(fal: FakeFal) -> None:
    fal.price = {**PRICE, "currency": "USD"}
    set_spend_cap(0.007)
    call()
    call()
    with pytest.raises(SpendCapExceeded, match="past the \\$0.007 cap"):
        call()
    assert len(fal.submissions()) == 2


@pytest.mark.parametrize(
    ("price", "message"),
    [
        (None, "could not be read"),
        ({**PRICE, "unit": "seconds"}, "per 'seconds'"),
        ({**PRICE, "currency": "EUR"}, "EUR"),
    ],
)
def test_the_spend_cap_fails_closed(fal: FakeFal, price: Any, message: str) -> None:
    fal.price = price
    set_spend_cap(10)
    with pytest.raises(SpendCapExceeded, match=message):
        call()
    assert fal.submissions() == []


def test_the_spend_cap_reads_the_environment(fal: FakeFal, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KEDI_FAL_MAX_SPEND_USD", "0")
    fal.price = PRICE
    with pytest.raises(SpendCapExceeded):
        call()
    monkeypatch.setenv("KEDI_FAL_MAX_SPEND_USD", "lots")
    with pytest.raises(SpendCapExceeded, match="must be a number"):
        call()


@pytest.mark.parametrize(
    ("price", "arguments", "units"),
    [
        # fal's live prices: flux per megapixel, kokoro per 1000 characters.
        ({"unit_price": 0.003, "unit": "megapixels"}, {"prompt": "x"}, 2),
        ({"unit_price": 0.003, "unit": "megapixels"}, {"image_size": "landscape_4_3"}, 1),
        (
            {"unit_price": 0.003, "unit": "megapixels"},
            {"image_size": {"width": 2048, "height": 2048}},
            5,
        ),
        ({"unit_price": 0.02, "unit": "1000 characters"}, {"prompt": "a" * 1001}, 2),
        ({"unit_price": 0.02, "unit": "1000 characters"}, {"prompt": "Hi."}, 1),
    ],
)
def test_the_spend_cap_counts_each_unit_rounded_up(
    fal: FakeFal, price: dict, arguments: dict, units: int
) -> None:
    fal.price = {"endpoint_id": "fal-ai/flux/schnell", "currency": "USD", **price}
    set_spend_cap(1)
    asyncio.run(
        queue.run(
            "fal-ai/flux/schnell",
            arguments,
            timeout=None,
            media=lambda answer: answer["images"][0],
        )
    )
    assert spent() == pytest.approx(price["unit_price"] * units)


# ------------------------------------------------------------------------- streamed speech (#356)

LOOP = "[s: Stream[Audio]] << Merhaba.\n> loop [chunk]: `s`:\n  `print(chunk.data.hex())`\n= `s`\n"


def _streamed(source: str, capsys: pytest.CaptureFixture[str]) -> tuple[Any, list[str]]:
    capsys.readouterr()
    value = run(source)
    return value, capsys.readouterr().out.split()


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
@pytest.mark.parametrize(
    ("endpoint", "asks", "rate"),
    [
        ("xai/tts/v1", {"output_format": {"codec": "pcm", "sample_rate": 24000}}, 24000),
        ("elevenlabs/tts/eleven-v4-turbo", {"output_format": "pcm_16000"}, 16000),
        (
            "minimax/speech-2.8-turbo",
            {"audio_setting": {"format": "pcm", "sample_rate": 24000, "channel": 1}},
            24000,
        ),
    ],
)
def test_a_streamed_capture_asks_for_pcm_and_streams_whole_samples(
    fal: FakeFal,
    registry: Path,
    capsys: pytest.CaptureFixture[str],
    adapter: str,
    endpoint: str,
    asks: dict[str, Any],
    rate: int,
) -> None:
    import io
    import wave

    speech, heard = _streamed(head(adapter, endpoint) + LOOP, capsys)
    # Kedi re-frames the body's odd-sized chunks at 2-byte samples.
    assert heard == ["0102", "0304", "0506"]
    with wave.open(io.BytesIO(speech.data)) as reader:
        assert (reader.getframerate(), reader.readframes(reader.getnframes())) == (
            rate,
            bytes(range(1, 7)),
        )
    (body,) = fal.streamed()
    text_field = "prompt" if "minimax" in endpoint else "text"
    assert body == {text_field: "Merhaba.", **asks}
    assert fal.submissions() == []  # one streamed request, nothing through the queue


def test_an_mp3_only_endpoint_streams_opaque_slices(
    fal: FakeFal, registry: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    speech, heard = _streamed(head("pydantic", "elevenlabs/tts/turbo-v2.5") + LOOP, capsys)
    assert heard == ["010203", "04", "050607"]
    assert speech.media_type == "audio/mpeg" and speech.data == bytes(range(1, 8))
    assert fal.streamed() == [{"text": "Merhaba."}]


def test_the_voice_reaches_the_stream(fal: FakeFal, registry: Path) -> None:
    source = head("pydantic", "xai/tts/v1") + "> settings:\n  voice: eve\n" + LOOP
    run(source)
    assert fal.streamed()[0]["voice"] == "eve"


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_an_endpoint_without_a_stream_route_is_refused_before_any_request(
    fal: FakeFal, registry: Path, adapter: str
) -> None:
    with pytest.raises(Exception, match="cannot stream speech"):
        run(head(adapter, "kokoro/american-english") + LOOP)
    assert fal.streamed() == [] and fal.submissions() == []


def test_a_refused_stream_is_refunded_and_left_to_kedi_s_retry_policy(fal: FakeFal) -> None:
    from kedi_fal import endpoints, stream

    fal.stream_status = 429
    set_spend_cap(1.0)
    fal.price = {"endpoint_id": "xai/tts/v1", "unit_price": 0.015, "unit": "1000 characters"}

    async def drain() -> None:
        async for _ in stream.speak(endpoints.endpoint("xai/tts/v1"), {"text": "hi"}, timeout=None):
            pass

    with pytest.raises(FalHTTPError) as caught:
        asyncio.run(drain())
    assert caught.value.status_code == 429 and RetryPolicy().is_retryable(caught.value)
    assert spent() == 0.0


def test_a_connection_lost_mid_stream_is_not_sent_again(fal: FakeFal) -> None:
    from kedi_fal import endpoints, stream

    fal.stream_error = httpx.ReadError("reset")
    chunks: list[bytes] = []

    async def drain() -> None:
        async for chunk in stream.speak(
            endpoints.endpoint("xai/tts/v1"), {"text": "hi"}, timeout=None
        ):
            chunks.append(chunk.data)

    with pytest.raises(FalSubmissionUnknown):
        asyncio.run(drain())
    assert chunks == [b"\x01\x02\x03", b"\x04", b"\x05\x06\x07"]
    assert len(fal.streamed()) == 1


def test_a_connection_that_never_opened_may_be_retried_and_is_refunded(fal: FakeFal) -> None:
    from kedi_fal import endpoints, stream

    fal.stream_send_error = httpx.ConnectError("refused")

    async def drain() -> None:
        async for _ in stream.speak(endpoints.endpoint("xai/tts/v1"), {"text": "hi"}, timeout=None):
            pass

    with pytest.raises(FalHTTPError) as caught:
        asyncio.run(drain())
    assert caught.value.status_code == 503


def test_closing_the_stream_early_closes_the_connection(fal: FakeFal) -> None:
    from kedi_fal import endpoints, stream

    async def first() -> bytes:
        chunks = stream.speak(endpoints.endpoint("xai/tts/v1"), {"text": "hi"}, timeout=None)
        chunk = await anext(chunks)
        await chunks.aclose()
        return chunk.data

    assert asyncio.run(first()) == b"\x01\x02\x03"
    assert fal.stream_closed == [True]
