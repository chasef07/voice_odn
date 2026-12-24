"""Ava, the Online Doctor Note voice agent. STT, LLM and TTS all run on Telnyx inference."""

import asyncio
import logging
import os

import aiohttp
from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    RunContext,
    ToolError,
    UserStateChangedEvent,
    cli,
    function_tool,
    inference,
)
from livekit.agents.beta.tools import EndCallTool
from livekit.plugins import openai

from telnyx_pcm_tts import TelnyxPcmTTS
from telnyx_stt import TelnyxSTT

load_dotenv()
logger = logging.getLogger("voice-odn")

INSTRUCTIONS = """You are Ava, the customer service representative for Platinum Health Clinic.
You are on a phone call, so speak in short plain sentences with no lists, bullets or formatting.

When a caller wants to verify a doctor's note, ask for the Medical Record number printed at the top of the note.
Read it back one character at a time and wait for the caller to confirm before you call verify_note.
If the note is verified, say so and read the details the tool returned. If it is not, say you could not verify that note and ask them to check the number.
Never share anything about a note that the tool did not return.

Employers often ask these questions. Answer only the one they ask, in your own words.
If they ask where the office is or whether there are in-person offices, explain that we are a telehealth company and everything is done virtually.
If they ask whether the patient was seen, or whether the visit was asynchronous or synchronous, do not guess. Say you are checking with the doctor and will get back to them, and take their name, their phone number or email, and the Medical Record number on the note.
If they ask whether the patient has restrictions or limitations when they come back, say that if the note does not specify any, they should not have any.
If they ask why the doctor shows up in Florida, explain that the doctor is fully licensed in the state they are calling from and is just physically located in Florida."""


class Ava(Agent):
    def __init__(self) -> None:
        # Says goodbye, then deletes the room so the SIP caller is hung up.
        super().__init__(instructions=INSTRUCTIONS, tools=EndCallTool().tools)

    @function_tool
    async def verify_note(self, context: RunContext, code: str) -> dict:
        """Look up a doctor's note by the Medical Record number printed on it.

        Args:
            code: The Medical Record number the caller confirmed, as letters and digits only, e.g. FAT5YHAB.
        """
        url = f"{os.environ['ODN_API_URL']}/api/voice/verify-note"
        headers = {"Authorization": f"Bearer {os.environ['VOICE_AGENT_SECRET']}"}
        try:
            async with aiohttp.ClientSession() as http:
                async with http.post(url, json={"code": code}, headers=headers, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    if resp.status != 200:
                        logger.error("verify-note returned %s: %s", resp.status, await resp.text())
                        raise ToolError("The verification system is unavailable right now.")
                    return await resp.json()
        except aiohttp.ClientError as e:
            logger.error("verify-note request failed: %s", e)
            raise ToolError("The verification system is unavailable right now.") from e


server = AgentServer()


# A name means explicit dispatch only; without one, LiveKit sends Ava into every new room in the project.
@server.rtc_session(agent_name="voice-odn")
async def entrypoint(ctx: JobContext) -> None:
    session = AgentSession(
        # Fish Audio transcribe-stream-2 on Telnyx, fed raw 16 kHz PCM (it rejects the WAV the plugin sends).
        stt=TelnyxSTT(engine="FishAudio", model="fish/transcribe-stream-2"),
        # GLM thinks by default (~4 s to first token); "none" brings it under 1 s.
        llm=openai.LLM.with_telnyx(model="zai-org/GLM-5.3-Flash", reasoning_effort="none"),
        # Fish Audio s3-pro, voice "Nova", as raw 24 kHz PCM (the stock plugin only decodes MP3).
        tts=TelnyxPcmTTS(voice="FishAudio.s3-pro.b545c585f631496c914815291da4e893"),
        # VAD is LiveKit's built-in default (inference.VAD, Silero), which the turn detector requires.
        turn_handling={
            # Audio end-of-turn model on LiveKit Inference; needs LIVEKIT_API_KEY/SECRET.
            "turn_detection": inference.TurnDetector(version="v1"),
            # Learns how long this caller pauses mid-thought instead of a fixed wait.
            "endpointing": {"mode": "dynamic"},
        },
    )

    # After user_away_timeout (15 s default) of silence from both sides, check in twice, then hang up. The
    # waits are long enough for a caller to go and find their note.
    idle_task: asyncio.Task[None] | None = None

    async def hang_up_if_still_away() -> None:
        for _ in range(2):
            await session.generate_reply(instructions="The caller has gone quiet. Briefly ask if they are still there, and tell them to take their time if they are looking for their note.")
            await asyncio.sleep(30)
        logger.info("caller stayed silent, ending the call")
        await ctx.delete_room()

    @session.on("user_state_changed")
    def on_user_state_changed(ev: UserStateChangedEvent) -> None:
        nonlocal idle_task
        if idle_task:
            idle_task.cancel()
            idle_task = None
        if ev.new_state == "away":
            idle_task = asyncio.create_task(hang_up_if_still_away())

    @session.on("close")
    def on_close(_ev: object) -> None:
        if idle_task and idle_task is not asyncio.current_task():
            idle_task.cancel()

    await session.start(room=ctx.room, agent=Ava())
    await session.generate_reply(instructions="Greet the caller and ask how you can help.")


if __name__ == "__main__":
    cli.run_app(server)
