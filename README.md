# kedi-fal

[fal](https://fal.ai) models for [Kedi](https://github.com/kedi-lang/kedi): image and speech
endpoints selected with `> model: fal/<endpoint>` on Kedi's Pydantic AI and LangChain adapters.

```sh
kedi add fal
```

```kedi
> import: media
> import: fal
> adapter: pydantic
> model: fal/flux/schnell
[cat: Image] << Draw a cat in a paper boat.
```

The text after `fal/` is a fal endpoint id without its `fal-ai/` owner, which nearly every
endpoint has: `fal/flux/schnell` is fal's `fal-ai/flux/schnell`. Write another owner's endpoints
whole, such as `fal/bria/text-to-image/3.2`. kedi-fal reads the endpoint from fal's public model
catalog when a program selects it, so a mistyped endpoint, a video model or a setting the endpoint
does not take is refused before any paid request.

Set `FAL_KEY` to your fal API key.

## What runs where

| Endpoint category | Pydantic AI (`FalModel`) | LangChain (`ChatFal`) |
| --- | --- | --- |
| text-to-image, image-to-image | `[x: Image] <<` | `[x: Image] <<` |
| text-to-speech, text-to-audio | `[x: Audio] <<` | `[x: Audio] <<` |

```kedi
> import: media
> import: fal
> adapter: pydantic
> model: fal/kokoro/american-english
> settings:
  voice: af_heart
[greeting: Audio] << Welcome aboard.
```

A speech endpoint whose catalog entry lists a `/stream` route (xAI TTS, ElevenLabs, MiniMax)
also streams `[x: Stream[Audio]] <<`. This needs a Kedi release with `Stream[Audio]`. Chunks
arrive as the endpoint speaks, about a second after the request:

```kedi
> import: media
> import: fal
> adapter: pydantic
> model: fal/xai/tts/v1
[speech: Stream[Audio]] << Read the release notes aloud.
> loop [chunk]: `speech`:
  `player.write(chunk.data)`
```

How the stream behaves:

- **Format.** kedi-fal asks for 24 kHz PCM where the endpoint offers PCM, and otherwise
  streams MP3 slices.
- **Request.** It is one request, and the spend cap reserves it as for `[x: Audio]`.
- **Ending early.** Ending the stream early closes the connection.
- **Endpoints without a stream route.** They are refused before any request.

An image attached to the prompt goes to an image-to-image endpoint as its input image:

```kedi
> import: media
> import: fal
> adapter: pydantic
> model: fal/flux-kontext/dev

@hat(photo: Image) -> Image:
  [edited: Image] << Give <<photo>> a sailor hat.
  = `edited`
```

## Settings

| Setting | Meaning |
| --- | --- |
| `seed` | the endpoint's seed |
| `timeout` | seconds to wait for the job (default 300); the job is cancelled after it |
| `voice` | a speech endpoint's voice |
| `image_size` | an image endpoint's size, such as `square_hd` or `landscape_16_9` |
| `num_inference_steps` | an image endpoint's step count |
| `guidance_scale` | an image endpoint's guidance scale |

A setting the selected endpoint does not take is refused before the request.

## Requests and charges

- **Each call submits its job once.** fal's Python client retries submissions on its own, which can
  run and bill a job twice after a dropped connection. kedi-fal sends the submission itself, once,
  and lets fal's client poll and fetch the result. A submission fal rejects before running (429,
  an overloaded service) is reported with its HTTP status, so Kedi's retry policy, and a
  `> budget:` request limit, decide whether to try again.
- **A dropped connection after sending** is reported, not retried: fal may have accepted the job.
- **A job past its timeout is cancelled.** fal may still bill a job that had already started.
- **Spend cap.** Set `KEDI_FAL_MAX_SPEND_USD` (or call `kedi_fal.set_spend_cap`) to cap what one
  process spends. Each request reads its endpoint's unit price first and is refused when the
  running total would pass the cap. Per-megapixel and per-1000-character prices are counted at an
  upper bound (rounded up; an image without a size counts as 1024x1024). The cap fails closed:
  while it is set, an endpoint whose price cannot be read, or that is charged per a unit kedi-fal
  cannot estimate before the request (seconds, say), is refused.

## Python

The classes are ordinary framework models:

```python
from kedi.agent_adapter import PydanticAdapter
from kedi_fal import FalModel

adapter = PydanticAdapter(FalModel(model="flux/schnell"))
```

## License

Apache-2.0
