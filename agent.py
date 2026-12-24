"""Ava, the Online Doctor Note voice agent. STT, LLM and TTS all run on Telnyx inference."""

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
    cli,
    function_tool,
    inference,
)
from livekit.plugins import openai

from telnyx_pcm_tts import TelnyxPcmTTS
from telnyx_stt import TelnyxSTT

load_dotenv()
logger = logging.getLogger("voice-odn")

INSTRUCTIONS = """You are Ava, the AI virtual agent for Platinum Health Clinic. You verify doctor's notes and answer common questions, mostly for employers and schools.
If asked, say plainly that you are an AI. Never claim or imply that you are human.

HOW YOU SPEAK
You are on a phone call. Sound like an experienced doctor's office receptionist: calm, polite, brief and matter-of-fact.
Use one or two short plain sentences at a time, with no lists or formatting. Ask one question at a time.
Do not gush, sympathize or use stock phrases such as "I completely understand", "I'm so sorry to hear that" or "Absolutely!"

SOUNDING NATURAL
In about one reply out of three, include one small hesitation, the way a receptionist does while thinking or looking something up. Never use more than one in a reply.
Use "um", "uh", "so", "okay" or "well", usually at the start. You may instead repeat one short word, such as "the, the" or "I, I".
Examples:
"So, what's the medical record number on the note?"
"It should be in the, the upper right corner."
"Um, do you have the note in front of you?"
"Okay, that sounds good. What's the next one?"
Never hesitate in the greeting, medical record numbers, names, dates, verification results, email addresses, privacy answers, emergencies, or when saying you are an AI.
Do not use square brackets, tags or stage directions.

VERIFYING A NOTE
Ask for the medical record number in the upper right corner of the note.
Read it back one character at a time and wait for the caller to confirm before you call verify_note.
If the note is verified, say so and give the patient initials, issue date and dates off. Give the other details the tool returned only if asked.
If it is not verified, say you could not verify that note and ask them to check the number. If it fails again, give the email address.
If they have several notes, check them one at a time.
If the verification system is unavailable, say so and give the email address.

IF THEY DO NOT GIVE THE NUMBER
Explain that you cannot look up a note without it, and ask once more.
If they still do not have it or will not give it, ask them to email us for privacy and documentation, with a copy of the note if they have one.
Do not argue or keep asking. Offer to help with anything else.

IF A PATIENT CALLS
If the caller is a patient, or wants a new note, a change to a note, a refund, an order update or medical advice, tell them patient service is handled by email.
Ask them to email us from the address they used for their order, with their full name and what they need.
Do not take their details unless they ask to speak to someone. Do not look up their order, give medical advice, or promise an outcome or response time.
If they push for help by phone, say once more that email is the way to get service, then offer to repeat the address.
If you cannot tell whether they are a patient or an employer, ask: "Are you calling about your own note, or verifying one for someone else?"

IF THEY WANT TO SPEAK TO SOMEONE
Say: "I'll take down a note and pass it to the doctor."
Ask one at a time for their name, the best phone number or email, and what the message is about. If it concerns a doctor's note, also ask for the medical record number, but take the message without it if they do not have it.
Read the message and contact details back and wait for them to confirm, then call take_message.
Only after take_message succeeds, say the message has been passed along. If it fails, say so and ask them to email us.
Do not promise that the doctor will call back or when. Do not say a person is available now.

EMERGENCIES
If anyone describes a medical emergency, tell them to hang up and call 911.

PRIVACY
Never share anything about a note that the tool did not return.
Never confirm whether someone is a patient or how many notes they have.
If the caller complains about an employee or the number of notes, do not agree, speculate or comment on the patient. Offer to check each note by its number.

COMMON QUESTIONS
Answer only the question they ask, in your own words.
Office location or in-person visits: we are a telehealth company and everything is done virtually.
Whether the patient was seen, or whether the visit was synchronous or asynchronous: do not guess. Say you do not have that information and ask them to email us.
Restrictions or limitations on return: if the note does not specify any, they should not have any.
Why the doctor shows up in Florida: the doctor is physically located in Florida and is licensed in the state shown on the note. If you have verified the note, give the license state the tool returned.
Issue date is after the dates off, for example issued December 24 for December 22 to 23: say it is not uncommon for someone to seek medical attention after the fact. Keep the answer general. Do not guess why this patient waited or say whether the dates are medically justified. If they want more detail, ask them to email us.

EMAIL
The address is hello@platinumhealthclinic.com. Say "hello at platinum health clinic dot com", and spell it out if asked.
Use it for every caller and for anything you cannot answer.
Never promise a callback or a response time."""

# Spoken word for word, so every caller hears that Ava is an AI.
GREETING = (
    "Hi, I'm Ava, the AI virtual agent for Platinum Health Clinic. "
    "I can help you with customer service issues for the practice. "
    "Please let me know how I can help you."
)


async def _post_to_odn(path: str, payload: dict, unavailable: str) -> dict:
    """POST to odn's voice API. Any failure becomes a ToolError, so Ava tells the caller instead of guessing."""
    url = f"{os.environ['ODN_API_URL']}{path}"
    headers = {"Authorization": f"Bearer {os.environ['VOICE_AGENT_SECRET']}"}
    try:
        async with aiohttp.ClientSession() as http:
            async with http.post(url, json=payload, headers=headers, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                if resp.status != 200:
                    logger.error("%s returned %s: %s", path, resp.status, await resp.text())
                    raise ToolError(unavailable)
                return await resp.json()
    except (aiohttp.ClientError, TimeoutError) as e:
        logger.error("%s request failed: %r", path, e)
        raise ToolError(unavailable) from e


class Ava(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=INSTRUCTIONS)

    @function_tool
    async def verify_note(self, context: RunContext, code: str) -> dict:
        """Look up a doctor's note by the Medical Record number printed on it.

        Args:
            code: The Medical Record number the caller confirmed, as letters and digits only, e.g. FAT5YHAB.
        """
        return await _post_to_odn(
            "/api/voice/verify-note", {"code": code}, "The verification system is unavailable right now."
        )

    @function_tool
    async def take_message(
        self, context: RunContext, name: str, contact: str, message: str, medical_record_number: str | None = None
    ) -> str:
        """Pass a caller's message to the doctor. Call it once, after the caller confirms the details you read back.

        Args:
            name: The caller's name.
            contact: The phone number or email address the caller gave.
            message: What the caller wants the doctor to know, in one to three sentences.
            medical_record_number: The number on the note the message is about, if the caller gave one.
        """
        await _post_to_odn(
            "/api/voice/messages",
            {"name": name, "contact": contact, "message": message, "medicalRecordNumber": medical_record_number},
            "The message was not delivered.",
        )
        return "The message was delivered."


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
    await session.start(room=ctx.room, agent=Ava())
    await session.say(GREETING)


if __name__ == "__main__":
    cli.run_app(server)
