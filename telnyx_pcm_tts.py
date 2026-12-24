"""Telnyx text-to-speech that receives raw PCM instead of MP3.

The livekit-plugins-telnyx TTS always decodes MP3. Telnyx's WebSocket can send 16-bit mono PCM
instead (audio_format=pcm, sample_rate 8000, 16000 or 24000), which skips the MP3 encode and
decode. LiveKit splits replies into sentences for a non-streaming TTS and requests them one at a
time; they all share one WebSocket, which stays open between sentences and replies.
"""

import asyncio
import base64
import json
import logging
import os

import aiohttp
from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    tts,
    utils,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS

logger = logging.getLogger("voice-odn")

URL = "wss://api.telnyx.com/v2/text-to-speech/speech"
# An open WebSocket can die silently while the caller talks, so give up on a reused one quickly.
REUSED_FIRST_AUDIO_TIMEOUT = 3.0


class TelnyxPcmTTS(tts.TTS):
    def __init__(self, *, voice: str, sample_rate: int = 24000) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False), sample_rate=sample_rate, num_channels=1
        )
        self.voice = voice
        self.pool = utils.ConnectionPool[aiohttp.ClientWebSocketResponse](
            connect_cb=self._connect, close_cb=self._close, max_session_duration=300
        )

    async def _connect(self, timeout: float) -> aiohttp.ClientWebSocketResponse:
        params = {"voice": self.voice, "audio_format": "pcm", "sample_rate": str(self.sample_rate)}
        headers = {"Authorization": f"Bearer {os.environ['TELNYX_API_KEY']}"}
        session = utils.http_context.http_session()
        ws = await asyncio.wait_for(
            session.ws_connect(URL, params=params, headers=headers, timeout=aiohttp.ClientWSTimeout(ws_close=1)),
            timeout,
        )
        # Telnyx requires this first message, once per connection.
        await ws.send_str(json.dumps({"text": " "}))
        return ws

    async def _close(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        await ws.close()

    def prewarm(self) -> None:
        self.pool.prewarm()

    async def aclose(self) -> None:
        await self.pool.aclose()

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
        try:
            while not await self._speak(engine, output_emitter):
                logger.info("Telnyx TTS connection had gone stale, reconnecting")
        except aiohttp.WSServerHandshakeError as e:
            raise APIStatusError(message=e.message, status_code=e.status, body=None) from e
        except TimeoutError as e:
            raise APITimeoutError() from e
        except aiohttp.ClientError as e:
            raise APIConnectionError() from e
        output_emitter.flush()

    async def _speak(self, engine: TelnyxPcmTTS, output_emitter: tts.AudioEmitter) -> bool:
        """Send one sentence and push its audio. False means a reused connection was dead; try again."""
        ws = await engine.pool.get(timeout=self._conn_options.timeout)
        reused = engine.pool.last_connection_reused
        heard = done = False
        try:
            # flush speaks the sentence now. An empty text would too, but it also closes the connection.
            await ws.send_str(json.dumps({"text": self._input_text, "flush": True}))
            while not done:
                limit = self._conn_options.timeout
                if reused and not heard:
                    limit = min(limit, REUSED_FIRST_AUDIO_TIMEOUT)
                msg = await ws.receive(timeout=limit)
                if msg.type != aiohttp.WSMsgType.TEXT:
                    break
                data = json.loads(msg.data)
                if error := data.get("error") or data.get("errors"):
                    raise APIStatusError(message=str(error), status_code=-1, body=data)
                if data.get("audio"):
                    heard = True
                    output_emitter.push(base64.b64decode(data["audio"]))
                # On a reused connection, a final before any audio belongs to the previous sentence.
                done = bool(data.get("isFinal")) and (heard or not reused)
        except (aiohttp.ClientError, TimeoutError):
            if reused and not heard:
                return False
            raise
        finally:
            # Leftover audio would play in the next sentence, so keep only connections that finished cleanly.
            if done:
                engine.pool.put(ws)
            else:
                engine.pool.remove(ws)
        if not done and not heard:
            if reused:
                return False
            raise APIConnectionError("Telnyx closed the TTS connection before sending audio")
        if not done:
            logger.warning("Telnyx closed the TTS connection before marking the sentence final")
        return True
