"""Telnyx text-to-speech that receives raw PCM instead of MP3.

The livekit-plugins-telnyx TTS always decodes MP3. Telnyx's WebSocket can send 16-bit mono PCM
instead (audio_format=pcm, sample_rate 8000, 16000 or 24000), which skips the MP3 encode and
decode. Each reply is one WebSocket: sentences are sent as the LLM writes them, and one empty
text at the end tells Telnyx to speak what is left and close.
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
    tokenize,
    tts,
    utils,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS

logger = logging.getLogger("telnyx-pcm-tts")

URL = "wss://api.telnyx.com/v2/text-to-speech/speech"

# Telnyx should close the connection when a reply is done. If it doesn't, the reply ends after this many
# seconds without a message. A final message can be for an earlier sentence, so it only shortens the wait.
QUIET_AFTER_AUDIO = 5.0
QUIET_AFTER_FINAL = 1.5


class TelnyxPcmTTS(tts.TTS):
    def __init__(self, *, voice: str, sample_rate: int = 24000) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=True), sample_rate=sample_rate, num_channels=1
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
        return self._synthesize_with_stream(text, conn_options=conn_options)

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.SynthesizeStream:
        return _ReplyStream(tts=self, conn_options=conn_options)

    async def connect(self, timeout: float) -> aiohttp.ClientWebSocketResponse:
        params = {"voice": self.voice, "audio_format": "pcm", "sample_rate": str(self.sample_rate)}
        headers = {"Authorization": f"Bearer {os.environ['TELNYX_API_KEY']}"}
        return await asyncio.wait_for(
            utils.http_context.http_session().ws_connect(
                URL, params=params, headers=headers, timeout=aiohttp.ClientWSTimeout(ws_close=1)
            ),
            timeout,
        )


class _ReplyStream(tts.SynthesizeStream):
    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        engine: TelnyxPcmTTS = self._tts  # type: ignore[assignment]
        request_id = utils.shortuuid()
        output_emitter.initialize(
            request_id=request_id,
            sample_rate=engine.sample_rate,
            num_channels=1,
            mime_type="audio/pcm",
            stream=True,
        )
        # Connect on the first word, so the connection is ready by the first full sentence. A reply that is
        # only a tool call has no words and needs no connection.
        opening = ""
        async for data in self._input_ch:
            if isinstance(data, str):
                opening += data
                if opening.strip():
                    break
        if not opening.strip():
            return
        output_emitter.start_segment(segment_id=request_id)
        try:
            ws = await engine.connect(self._conn_options.timeout)
            try:
                await self._speak(ws, opening, output_emitter)
            finally:
                await ws.close()
        except aiohttp.WSServerHandshakeError as e:
            raise APIStatusError(message=e.message, status_code=e.status, body=None) from e
        except TimeoutError as e:
            raise APITimeoutError() from e
        except aiohttp.ClientError as e:
            raise APIConnectionError() from e

    async def _speak(
        self, ws: aiohttp.ClientWebSocketResponse, opening: str, output_emitter: tts.AudioEmitter
    ) -> None:
        sentences = tokenize.blingfire.SentenceTokenizer().stream()
        heard = all_sent = False

        async def read_reply() -> None:
            sentences.push_text(opening)
            async for data in self._input_ch:
                if isinstance(data, str):
                    sentences.push_text(data)
            sentences.end_input()

        async def send_sentences() -> None:
            nonlocal all_sent
            try:
                await ws.send_str(json.dumps({"text": " "}))
                async for sentence in sentences:
                    self._mark_started()
                    # Without flush, Telnyx holds a sentence until the next one arrives.
                    await ws.send_str(json.dumps({"text": f"{sentence.token} ", "flush": True}))
                await ws.send_str(json.dumps({"text": ""}))
            except aiohttp.ClientError:
                return  # Telnyx closed the connection; the loop below reports it.
            all_sent = True
            # No limit before this point: the LLM may still be writing.
            wait_until(QUIET_AFTER_AUDIO if heard else self._conn_options.timeout)

        def wait_until(seconds: float) -> None:
            deadline.reschedule(asyncio.get_running_loop().time() + seconds)

        tasks: list[asyncio.Task[None]] = []
        try:
            async with asyncio.timeout(None) as deadline:
                tasks = [asyncio.create_task(read_reply()), asyncio.create_task(send_sentences())]
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        break
                    data = json.loads(msg.data)
                    if error := data.get("error") or data.get("errors"):
                        raise APIStatusError(message=str(error), status_code=-1, body=data)
                    if data.get("audio"):
                        heard = True
                        output_emitter.push(base64.b64decode(data["audio"]))
                    if data.get("isFinal"):
                        output_emitter.flush()
                    if all_sent and heard:
                        wait_until(QUIET_AFTER_FINAL if data.get("isFinal") else QUIET_AFTER_AUDIO)
        except TimeoutError:
            if not heard:
                raise
            logger.debug("Telnyx left the connection open after the reply")
        finally:
            await utils.aio.cancel_and_wait(*tasks)
            await sentences.aclose()
        if not all_sent:
            raise APIConnectionError("Telnyx closed the TTS connection before the reply was finished")
