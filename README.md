# Voice AI Backend

An asynchronous FastAPI WebSocket backend for a voice assistant. The service
bridges browser microphone audio to Sarvam speech-to-text, retrieves context
from LanceDB, generates a response with Groq, and sends synthesized speech
back to the client through Sarvam text-to-speech.

## API URL:

wss://hhg-backend--0000001.orangepebble-efef5f40.centralindia.azurecontainerapps.io/api/v1/ws/hi-IN.

hi-IN is the target language. It's a path parameter. But for now there's only test vector db. So it's hardcoded in the API.

## Architecture

```text
Browser microphone
        | binary PCM frames
        v
FastAPI WebSocket
        | speech-to-text
        v
Sarvam STT -> embeddings -> LanceDB -> Groq -> Sarvam TTS
        ^                                             |
        | JSON transcript events       binary audio frames
        +---------------------------------------------+
```

## Requirements

- Python 3.11 or later
- Redis, for distributed rate limiting
- Sarvam API credentials
- Groq API credentials

The embedding model is included in `models/multilingual-e5-small-onnx`, and
the LanceDB data used by the service is included in `test_lancedb_data`.

## Configuration

Create a `.env` file in the project root:

```dotenv
SARVAM_API_KEY=your-sarvam-api-key
GROQ_API_KEY=your-groq-api-key
REDIS_URL=redis://localhost:6379/0
```

`REDIS_URL` defaults to `redis://localhost:6379/0` when it is omitted. Keep
`.env` private and do not commit it.

## Install and run locally

Using `uv` (recommended):

```bash
uv sync
uv run uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

The HTTP health endpoint is available at `http://localhost:8000/` and returns:

```json
{ "msg": "api's base url strts frm /api/v1" }
```

The application entry point is `src.main:app`.

## WebSocket endpoint

```text
ws://localhost:8000/api/v1/ws/{lang}
```

For the deployed service, use:

```text
wss://hhg-backend--0000001.orangepebble-efef5f40.centralindia.azurecontainerapps.io/api/v1/ws/{lang}
```

`lang` is passed to Sarvam as `language_code`, for example `hi-IN`, `ta-IN`,
or `en-IN`. The service currently opens the `hi` LanceDB table for retrieval,
regardless of the requested language.

## WebSocket protocol

### Client to server

Send microphone audio as **binary WebSocket frames**. The backend forwards
each frame to Sarvam STT. The current implementation does not accept a JSON
audio payload or a client `interrupt` message.

The audio format must be compatible with the Sarvam real-time STT endpoint.
Confirm the exact sample format, sample rate, and frame duration with the
Sarvam API configuration used by the frontend before deploying.

### Server to client

The server forwards Sarvam STT text events as JSON text frames. A typical
transcript event has this shape:

```json
{
  "event": "transcript.final",
  "text": "..."
}
```

When a final transcript starts the RAG, Groq, and TTS pipeline, the backend
can send these JSON events:

```json
{ "event": "llm.response", "text": "..." }
```

```json
{ "event": "audio.complete" }
```

```json
{ "event": "audio.interrupt" }
```

The response audio is sent as **binary WebSocket frames** containing the
decoded audio returned by Sarvam TTS. It is not sent as base64 inside a JSON
`audio_chunk` message. If the pipeline fails, the server attempts to send:

```json
{
  "event": "llm.error",
  "text": "Sorry, I lost my connection. Could you repeat that?"
}
```

### Barge-in behavior

While the assistant is generating a response, a Sarvam
`transcript.partial` event cancels the current response task and causes the
backend to send `audio.interrupt`. The frontend should stop or flush queued
audio when it receives that event.

## Rate limiting and timeouts

Each incoming audio frame consumes one token from a Redis-backed token bucket
identified by the client IP address.

- Bucket capacity: 60 frames
- Refill rate: 30 frames per second
- Limit response: WebSocket close code `1008` with reason `Rate Limit Exceeded`
- Client inactivity: WebSocket close code `1011` after 10 seconds when the
  assistant is not processing a response
- Redis failure: requests fail open, so rate limiting is temporarily bypassed

The frontend should treat `1008` as a rate-limit response and reconnect with
backoff. It should treat `1011` as an inactivity or server failure and allow a
new session.

## Minimal browser client

```typescript
const socket = new WebSocket(
  "wss://hhg-backend--0000001.orangepebble-efef5f40.centralindia.azurecontainerapps.io/api/v1/ws/hi-IN",
);

socket.binaryType = "arraybuffer";

socket.onmessage = (message) => {
  if (typeof message.data === "string") {
    const event = JSON.parse(message.data);

    if (event.event === "audio.interrupt") {
      // Stop or flush audio already queued for playback.
    }
  } else {
    // Decode and queue the binary TTS audio frame for playback.
  }
};

function sendAudioFrame(frame: ArrayBuffer) {
  if (socket.readyState === WebSocket.OPEN) {
    socket.send(frame);
  }
}
```

Create or resume the browser `AudioContext` from a user gesture, such as a
Start button click, before playing received audio. `AudioWorklet` can reduce
capture latency, but it is a frontend implementation choice; the backend
only requires binary frames accepted by Sarvam STT.

## Docker

The included `Dockerfile` uses `uv` and starts Uvicorn on port `8000` by
default. To build and run it locally:

```bash
docker build -t voice-ai-backend .
docker run --env-file .env -p 8000:8000 voice-ai-backend
```

The container also expects Redis to be reachable through `REDIS_URL`.

## `src/api/audio_route.py`

The active WebSocket route implementation is included below. The source file
also contains an older implementation inside a triple-quoted string, which is
not executed and is intentionally omitted here.

```python
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from dotenv import load_dotenv
import os
import websockets
import json
import asyncio
from ..services.create_embeddings import generate_embeddings
from ..services.call_to_groq import call_groq
from ..services.fetch_from_vectordb import vector_search
from ..services.token_bucket_algo import DistributedTokenBucket
from ..services.strip_reasoning import strip_reasoning
import redis.asyncio as redis
import redis.exceptions
import httpx
import base64

load_dotenv()

router = APIRouter(prefix="/ws")

redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")

redis_client = redis.Redis.from_url(redis_url, decode_responses=True)

rate_limiter = DistributedTokenBucket(redis_client)


@router.websocket("/{lang}")
async def websocket_endpoint(websocket: WebSocket, lang: str):
    await websocket.accept()
    uri = f"wss://api.sarvam.ai/speech-to-text-realtime/ws?language_code={lang}"
    headers = {"Api-Subscription-Key": os.getenv("SARVAM_API_KEY")}
    current_ai_task = None
    try:
        async with websockets.connect(
            uri, additional_headers=headers
        ) as websocket_sarvam:
            print("Successfully conn to sarvam")

            ai_is_thinking = asyncio.Event()

            async def stream_audio_to_sarvam():
                try:
                    while True:
                        client_ip = websocket.client.host
                        try:
                            data = await asyncio.wait_for(
                                websocket.receive_bytes(),
                                timeout=10.0,
                            )
                        except asyncio.TimeoutError:
                            if ai_is_thinking.is_set():
                                continue
                            print("Backend Timeout: Client was silent for too long.")
                            await websocket.close(
                                code=1011, reason="Inactivity Timeout"
                            )
                            return
                        is_allowed = True
                        try:
                            is_allowed = await rate_limiter.consume(
                                client_id=f"rate_limit:{client_ip}",
                                capacity=60,
                                refill_rate=30,
                            )
                        except redis.exceptions.RedisError as e:
                            print(f"Redis offline, failing open. Error: {e}")

                        if not is_allowed:
                            print(f"RATE LIMIT EXCEEDED for {client_ip}!")
                            await websocket.close(
                                code=1008, reason="Rate Limit Exceeded"
                            )
                            return
                        await websocket_sarvam.send(data)
                except WebSocketDisconnect:
                    print("Client disconn")

            async def generate_audio_response(user_text: str):
                """The complete RAG -> LLM -> TTS pipeline"""
                try:
                    # 1. RAG
                    query_vector = await asyncio.to_thread(
                        generate_embeddings, user_text
                    )
                    fetched_results = await asyncio.to_thread(
                        vector_search, query_vector
                    )
                    prompt = f"here is some user text in a native language and some context from the RAG DB. Return the reply to the user in their native language itself. Just return the reply and the context as it is. I need to check whether the context is getting / reaching you or not. Do not return any reasoning or explanation to the answer you gave. The language of user is: {lang}  User prompt: {user_text} Context: {fetched_results}"
                    # 2. Async Groq Call (Requires groq async client or httpx)
                    # This CAN be canceled mid-flight!
                    response_text = await asyncio.to_thread(call_groq, prompt)
                    response_text = strip_reasoning(response_text)

                    await websocket.send_json(
                        {"event": "llm.response", "text": response_text}
                    )

                    # 3. Async Sarvam TTS Call
                    # Send the LLM text to Sarvam's TTS endpoint
                    tts_uri = "wss://api.sarvam.ai/text-to-speech/ws?send_completion_event=true"
                    tts_payload = {
                        "inputs": [response_text],
                        "language_code": lang,
                        "speaker": "anushka",  # Or whatever voice model you prefer
                    }

                    async with websockets.connect(
                        tts_uri,
                        additional_headers={
                            "Api-Subscription-Key": os.getenv("SARVAM_API_KEY")
                        },
                    ) as tts_ws:

                        await tts_ws.send(
                            json.dumps(
                                {
                                    "type": "config",
                                    "data": {
                                        "language_code": lang,
                                        "speaker": "anushka",
                                    },
                                }
                            )
                        )

                        await tts_ws.send(
                            json.dumps(
                                {"type": "text", "data": {"text": response_text}}
                            )
                        )

                        await tts_ws.send(json.dumps({"type": "flush"}))
                        while True:
                            try:
                                tts_msg = await tts_ws.recv()
                                print(
                                    f"[TTS RAW] type={type(tts_msg)} preview={str(tts_msg)[:150]}"
                                )
                                tts_data = json.loads(tts_msg)

                                if tts_data.get("type") == "audio":
                                    # Sarvam still encodes WebSocket audio frames in Base64 JSON
                                    b64_audio = tts_data["data"]["audio"]
                                    audio_chunk = base64.b64decode(b64_audio)
                                    print(
                                        f"[TTS AUDIO] chunk received: {len(audio_chunk)} bytes"
                                    )

                                    # Pipe the binary chunk directly to the frontend!
                                    await websocket.send_bytes(audio_chunk)

                                elif tts_data.get("type") == "event":
                                    # This is the completion event triggered by our query parameter
                                    print(f"[TTS EVENT] {tts_data}")
                                    break

                            except websockets.exceptions.ConnectionClosed:
                                print("[TTS] Connection closed by server")
                                break  # Server closed connection normally

                        # Tell the frontend the audio stream is finished
                        await websocket.send_json({"event": "audio.complete"})
                except asyncio.CancelledError:
                    print("BARGE-IN TRIGGERED: AI generation gracefully aborted.")
                    raise  # Properly propagate the cancellation
                except RuntimeError:
                    print("WebSocket was closed before AI could send the response.")
                except Exception as e:
                    print(f"Pipeline Error: {e}")
                    try:
                        await websocket.send_json(
                            {
                                "event": "llm.error",
                                "text": "Sorry, I lost my connection. Could you repeat that?",
                            }
                        )
                    except RuntimeError:
                        pass
                finally:
                    ai_is_thinking.clear()

            async def stream_text_to_client():
                try:
                    final_response = {}
                    while True:
                        message = await websocket_sarvam.recv()
                        try:
                            data = json.loads(message)
                        except json.JSONDecodeError:
                            data = {}
                        if (
                            data.get("event") == "transcript.partial"
                            and ai_is_thinking.is_set()
                        ):
                            if current_ai_task and not current_ai_task.done():
                                print("User interrupted! Canceling AI task...")
                                current_ai_task.cancel()
                                # Tell frontend to immediately stop playing audio
                                await websocket.send_json({"event": "audio.interrupt"})

                        elif data.get("event") == "transcript.final":
                            if ai_is_thinking.is_set():
                                print(
                                    "AI is already thinking. Ignoring overlapping speech."
                                )
                                continue  # Skip this block entirely
                            ai_is_thinking.set()
                            print("FINALLYYYY")
                            user_text = data.get("text", "")

                            # Launch the pipeline in the background and track it!
                            current_ai_task = asyncio.create_task(
                                generate_audio_response(user_text)
                            )

                        else:
                            await websocket.send_text(message)
                except websockets.exceptions.ConnectionClosed:
                    print("Sarvam abruptly closed the connection.")
                except (WebSocketDisconnect, RuntimeError):
                    print("Client disconnected (Downlink ended)")

            uplink_task = asyncio.create_task(stream_audio_to_sarvam())
            downlink_task = asyncio.create_task(stream_text_to_client())
            done, pending = await asyncio.wait(
                [uplink_task, downlink_task], return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
    except Exception as e:
        print(f"Bridge error: {e}")
    finally:
        # Guarantee the port is freed on the OS level
        if current_ai_task and not current_ai_task.done():
            current_ai_task.cancel()
        try:
            await websocket.close()
            print("Server explicitly closed client connection.")
        except Exception:
            pass  # Socket was already destroyed by the client
```
