"""Telnyx streaming speech-to-text over its WebSocket, sending raw 16-bit PCM.

The livekit-plugins-telnyx STT always sends WAV, offers only lowercase engine names (which Telnyx
rejects) and cannot pick a model. Some engines (Fish Audio) accept only raw formats such as
linear16, so this sends linear16 and passes the engine and model straight through.
"""

import asyncio
import json
import os

import aiohttp
from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    stt,
    utils,
)
from livekit.agents.language import LanguageCode
from livekit.agents.types import NOT_GIVEN, NotGivenOr

URL = "wss://api.telnyx.com/v2/speech-to-text/transcription"


class TelnyxSTT(stt.STT):
    def __init__(
        self,
        *,
        engine: str = "FishAudio",
        model: str = "fish/transcribe-stream-2",
        language: str = "en",
        sample_rate: int = 16000,
    ) -> None:
        super().__init__(
            capabilities=stt.STTCapabilities(streaming=True, interim_results=True, offline_recognize=False)
        )
        self.engine = engine
        self._model = model
        self.language = language
        self.sample_rate = sample_rate

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return "telnyx"

    async def _recognize_impl(self, buffer, *, language=NOT_GIVEN, conn_options=DEFAULT_API_CONNECT_OPTIONS):
        raise NotImplementedError("TelnyxSTT only supports streaming")

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> stt.RecognizeStream:
        return _Stream(stt=self, conn_options=conn_options, sample_rate=self.sample_rate)


class _Stream(stt.RecognizeStream):
    async def _run(self) -> None:
        engine: TelnyxSTT = self._stt  # type: ignore[assignment]
        params = {
            "transcription_engine": engine.engine,
            "model": engine.model,
            "language": engine.language,
            "input_format": "linear16",
            "sample_rate": str(engine.sample_rate),
            "interim_results": "true",
        }
        headers = {"Authorization": f"Bearer {os.environ['TELNYX_API_KEY']}"}
        speaking = False

        async def send(ws: aiohttp.ClientWebSocketResponse) -> None:
            async for data in self._input_ch:
                if isinstance(data, rtc.AudioFrame):
                    await ws.send_bytes(data.data.tobytes())
            await ws.close()

        async def recv(ws: aiohttp.ClientWebSocketResponse) -> None:
            nonlocal speaking
            async for msg in ws:
                if msg.type != aiohttp.WSMsgType.TEXT:
                    break
                data = json.loads(msg.data)
                if data.get("errors"):
                    raise APIStatusError(message=str(data["errors"]), status_code=-1, body=data)
                text = data.get("transcript")
                if not text:
                    continue
                self._mark_provider_progress()
                if not speaking:
                    speaking = True
                    self._event_ch.send_nowait(stt.SpeechEvent(type=stt.SpeechEventType.START_OF_SPEECH))
                final = bool(data.get("is_final"))
                alt = stt.SpeechData(
                    language=LanguageCode(engine.language), text=text, confidence=data.get("confidence") or 0.0
                )
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=stt.SpeechEventType.FINAL_TRANSCRIPT if final else stt.SpeechEventType.INTERIM_TRANSCRIPT,
                        alternatives=[alt],
                    )
                )
                if final:
                    speaking = False
                    self._event_ch.send_nowait(stt.SpeechEvent(type=stt.SpeechEventType.END_OF_SPEECH))

        try:
            async with utils.http_context.http_session().ws_connect(URL, params=params, headers=headers) as ws:
                tasks = [asyncio.create_task(send(ws)), asyncio.create_task(recv(ws))]
                try:
                    await asyncio.gather(*tasks)
                finally:
                    await utils.aio.gracefully_cancel(*tasks)
        except aiohttp.WSServerHandshakeError as e:
            raise APIStatusError(message=e.message, status_code=e.status, body=None) from e
        except aiohttp.ClientError as e:
            raise APIConnectionError() from e
