"""Sends each finished call to odn, which shows it on the admin portal's Calls tab."""

import asyncio
import logging
import os
import re
from datetime import UTC, datetime

import aiohttp
from livekit.agents import JobContext

logger = logging.getLogger("call-log")

SPEAKERS = {"assistant": "agent", "user": "caller"}
RETRY_DELAYS = (2, 10, 30)


def caller_phone(ctx: JobContext) -> str | None:
    """The number the caller dialed from, or None if it is withheld. Read it while they are still in the room."""
    for participant in ctx.room.remote_participants.values():
        phone = participant.attributes.get("sip.phoneNumber", "")
        if re.fullmatch(r"\+[1-9]\d{1,14}", phone):
            return phone
    return None


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, UTC).isoformat()


def _finished_call(ctx: JobContext) -> dict:
    report = ctx.make_session_report()
    # The job outlives the call by up to 20 s, so the session's close is when the call ended.
    ended_at = next((e.created_at for e in reversed(report.events) if e.type == "close"), report.timestamp)
    return {
        # Not the room name, which contains the caller's phone number.
        "sessionId": report.room_id,
        "callerPhone": ctx.primary_session.userdata.get("caller_phone"),
        "startedAt": _iso(min(report.started_at or ended_at, ended_at)),
        "endedAt": _iso(ended_at),
        "transcript": [
            {"speaker": SPEAKERS[item.role], "text": item.text_content, "at": _iso(item.created_at)}
            for item in report.chat_history.items
            if item.type == "message" and item.role in SPEAKERS and item.text_content
        ],
    }


async def send_call_to_portal(ctx: JobContext) -> None:
    """Runs after the caller is gone. Logs never include the phone number or the transcript."""
    if ctx.is_fake_job():
        return  # `agent.py console` is not a call.
    call = _finished_call(ctx)
    url = f"{os.environ['ODN_API_URL']}/api/voice/calls"
    headers = {"Authorization": f"Bearer {os.environ['VOICE_AGENT_SECRET']}"}
    async with aiohttp.ClientSession(headers=headers, timeout=aiohttp.ClientTimeout(total=15)) as http:
        # odn keeps the first copy of a session, so sending one again is safe.
        for delay in (*RETRY_DELAYS, None):
            try:
                async with http.post(url, json=call) as resp:
                    if resp.status < 300:
                        return
                    problem = f"status {resp.status}"
                    retry = resp.status >= 500 or resp.status == 429
            except (aiohttp.ClientError, TimeoutError) as e:
                problem, retry = type(e).__name__, True
            if delay is None or not retry:
                logger.error("call %s was not saved to the portal: %s", call["sessionId"], problem)
                return
            await asyncio.sleep(delay)
