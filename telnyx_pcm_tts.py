"""Telnyx text-to-speech that receives raw PCM instead of MP3.

The livekit-plugins-telnyx TTS always decodes MP3. Telnyx's WebSocket can send 16-bit mono PCM
instead (audio_format=pcm, sample_rate 8000, 16000 or 24000), which skips the MP3 encode and
decode. LiveKit splits replies into sentences for a non-streaming TTS, so each sentence is one
WebSocket request.
"""

import base64
import json
import os

import aiohttp
from livekit.agents import APIConnectionError, APIConnectOptions, APIStatusError, tts, utils
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS

URL = "wss://api.telnyx.com/v2/text-to-speech/speech"


class TelnyxPcmTTS(tts.TTS):
    def __init__(self, *, voice: str, sample_rate: int = 24000) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False), sample_rate=sample_rate, num_channels=1
        )
        self.voice = voice

    @property
    def model(self) -> str:
        return self.voice

    @property
    def provider(self) -> str:
        return "telnyx"

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.ChunkedStream:
        return _PcmChunkedStream(tts=self, input_text=text, conn_options=conn_options)


class _PcmChunkedStream(tts.ChunkedStream):
    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        engine: TelnyxPcmTTS = self._tts  # type: ignore[assignment]
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=engine.sample_rate,
            num_channels=1,
            mime_type="audio/pcm",
        )
        params = {"voice": engine.voice, "audio_format": "pcm", "sample_rate": str(engine.sample_rate)}
        headers = {"Authorization": f"Bearer {os.environ['TELNYX_API_KEY']}"}
        try:
            async with utils.http_context.http_session().ws_connect(
                URL, params=params, headers=headers, timeout=aiohttp.ClientWSTimeout(ws_close=10)
            ) as ws:
                for text in (" ", self._input_text, ""):
                    await ws.send_str(json.dumps({"text": text}))
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        break
                    data = json.loads(msg.data)
                    if data.get("errors"):
                        raise APIStatusError(message=str(data["errors"]), status_code=-1, body=data)
                    if data.get("audio"):
                        output_emitter.push(base64.b64decode(data["audio"]))
                    if data.get("isFinal"):
                        break
        except aiohttp.WSServerHandshakeError as e:
            raise APIStatusError(message=e.message, status_code=e.status, body=None) from e
        except aiohttp.ClientError as e:
            raise APIConnectionError() from e
        output_emitter.flush()
