# voice_odn

Ava, the Online Doctor Note voice agent. LiveKit Agents 1.9 with all inference on Telnyx:
Fish Audio STT (transcribe-stream-2), GLM-5.3-Flash LLM, Fish Audio TTS (s3-pro). Turn detection uses LiveKit's
TurnDetector v1 on LiveKit Inference (needs the LiveKit Cloud keys in `.env`).

## Run

```bash
cp .env.example .env        # add TELNYX_API_KEY, LiveKit Cloud keys, ODN_API_URL and VOICE_AGENT_SECRET
uv sync
uv run agent.py download-files
uv run agent.py console     # talk to Ava with your mic and speakers
```

`uv run agent.py console --text` chats by typing. To run against a LiveKit server instead,
add `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` to `.env` and use `uv run agent.py dev`.

Ava's `verify_note` tool calls odn's `POST /api/voice/verify-note`. `ODN_API_URL` is the odn origin
(e.g. `http://localhost:3000`) and `VOICE_AGENT_SECRET` must match the one odn is running with.

Her `take_message` tool calls odn's `POST /api/voice/messages` with the same token and the JSON body
`{ name, contact, message, medicalRecordNumber }` (`medicalRecordNumber` may be null). Any status other than 200 means
the message was not delivered, and Ava asks the caller to email instead.

## Deploy

Merging to `main` deploys Ava to LiveKit Cloud production (`.github/workflows/deploy.yml`). The workflow needs
the `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` repository secrets. Ava's own runtime secrets live in LiveKit.
