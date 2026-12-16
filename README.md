# Multilingual Voice AI Backend

An asynchronous FastAPI WebSocket backend for a real-time multilingual voice assistant with Retrieval-Augmented Generation (RAG). The service streams client microphone audio to Sarvam AI Speech-to-Text, retrieves grounded context from a local LanceDB vector store using ONNX embeddings, generates a response with Groq, and streams synthesized speech back via Sarvam AI Text-to-Speech.

## Architecture

### System & Component Architecture

```mermaid
flowchart TB
    Client["Client / Browser Microphone"]

    subgraph Backend["FastAPI Backend (src/main.py)"]
        Health["GET / Health Check"]
        WS["WebSocket /api/v1/ws/{lang} (src/api/audio_route.py)"]
        Uplink["Uplink Task: stream_audio_to_sarvam"]
        Downlink["Downlink Task: stream_text_to_client"]
        RL["DistributedTokenBucket (src/services/token_bucket_algo.py)"]

        subgraph Pipeline["Async AI Task: generate_audio_response"]
            Embed["generate_embeddings (src/services/create_embeddings.py)"]
            Search["vector_search (src/services/fetch_from_vectordb.py)"]
            GroqSvc["call_groq (src/services/call_to_groq.py)"]
            Strip["strip_reasoning (src/services/strip_reasoning.py)"]
            TTSClient["TTS WebSocket Streamer"]
        end
    end

    subgraph LocalAssets["Local Model & Vector Store"]
        ONNX["ONNX Model (models/multilingual-e5-small-onnx, 384-dim)"]
        Lance["LanceDB (lancedb_data/, 13 language tables)"]
    end

    subgraph External["External Services"]
        Redis[("Redis (Token Bucket State)")]
        SarvamSTT["Sarvam Real-Time STT WebSocket"]
        GroqAPI["Groq API (openai/gpt-oss-20b)"]
        SarvamTTS["Sarvam Streaming TTS WebSocket (speaker: aditya)"]
    end

    Client -- "HTTP GET /" --> Health
    Client -- "Binary audio frames" --> WS
    WS --> Uplink
    WS --> Downlink

    Uplink -- "Check IP rate limit (60 burst, 30/s)" --> RL
    RL <-- "Atomic Lua script (fail-open)" --> Redis
    Uplink -- "Forward audio bytes" --> SarvamSTT

    SarvamSTT -- "STT JSON events" --> Downlink
    Downlink -- "Raw STT events + audio.interrupt" --> Client
    Downlink -- "transcript.final (when idle)" --> Embed
    Downlink -. "transcript.partial -> cancel active task" .-> Pipeline

    Embed <-- "CPU inference" --> ONNX
    Embed --> Search
    Search <-- "Top-3 cosine search" --> Lance
    Search --> GroqSvc
    GroqSvc <-- "Streamed completion (tenacity retry x3)" --> GroqAPI
    GroqSvc --> Strip
    Strip -- "JSON llm.response" --> Client
    Strip -- "Cleaned reply text" --> TTSClient
    TTSClient <-- "Config, text, flush / Base64 audio" --> SarvamTTS
    TTSClient -- "Binary TTS audio + audio.complete / llm.error" --> Client
```

### Real-Time Streaming, RAG & Barge-In Flow

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant WS as FastAPI WS
    participant R as Redis
    participant STT as Sarvam STT
    participant RAG as ONNX + LanceDB
    participant LLM as Groq LLM
    participant TTS as Sarvam TTS

    C->>WS: Connect /api/v1/ws/{lang}
    WS->>STT: Open real-time STT WebSocket

    par Uplink (stream_audio_to_sarvam)
        loop Each incoming binary frame
            alt Idle timeout > 10s (and AI not thinking)
                WS-->>C: Close (1011 Inactivity Timeout)
            else Audio frame received
                C->>WS: Binary audio frame
                WS->>R: Evalsha Lua token bucket (cap=60, rate=30/s)
                alt Rate limit exceeded
                    R-->>WS: 0 (blocked)
                    WS-->>C: Close (1008 Rate Limit Exceeded)
                else Allowed or RedisError (fail-open)
                    R-->>WS: 1 (allowed)
                    WS->>STT: Forward binary audio frame
                end
            end
        end
    and Downlink (stream_text_to_client)
        loop Each STT JSON message
            STT-->>WS: STT event JSON
            alt transcript.partial while AI is thinking
                Note over WS: Cancel current_ai_task (abort RAG/LLM/TTS)
                WS-->>C: JSON event (audio.interrupt)
            else transcript.final when AI is idle
                Note over WS: Set ai_is_thinking & spawn generate_audio_response
                WS->>RAG: generate_embeddings(text) -> vector_search(vec, lang)
                RAG-->>WS: Top-3 context chunks
                WS->>LLM: call_groq(prompt, context, lang)
                LLM-->>WS: Streamed text -> strip_reasoning
                WS-->>C: JSON event (llm.response)
                WS->>TTS: Connect & send config, text, flush
                loop Until TTS completion event
                    TTS-->>WS: Base64 audio JSON chunk
                    WS-->>C: Binary decoded audio frame
                end
                WS-->>C: JSON event (audio.complete)
            else Other STT events
                WS-->>C: Forward raw STT JSON text
            end
        end
    end
```

## Features

- **Full-duplex WebSocket streaming:** Concurrent uplink (client audio -> Sarvam STT) and downlink (Sarvam events & TTS audio -> client) tasks.
- **Barge-in / interruption support:** Incoming `transcript.partial` events while a response is being generated cancel the active RAG/LLM/TTS pipeline and emit `audio.interrupt` to the client.
- **Local ONNX embeddings (no PyTorch at runtime):** Runs `multilingual-e5-small` via `onnxruntime` on CPU, generating 384-dimensional L2-normalized vectors with the `query: ` prefix expected by the index.
- **Multilingual LanceDB knowledge base:** Queries per-language tables under `lancedb_data/` across 13 Indian languages (`as-IN`, `bn-IN`, `gu-IN`, `hi-IN`, `kn-IN`, `ml-IN`, `mr-IN`, `or-IN`, `pa-IN`, `sa-IN`, `ta-IN`, `te-IN`, `ur-IN`).
- **Grounded LLM responses with retries:** Uses Groq (`openai/gpt-oss-20b`, `temperature=0.2`) with `tenacity` exponential-backoff retries (up to 3 attempts), `<think>` / `<reasoning>` tag stripping, and a `GUARDRAIL_NO_ANSWER` fallback.
- **Distributed Redis rate limiting:** Atomic Lua-script token bucket (`60`-frame burst, `30` frames/sec refill per client IP), failing open if Redis is unavailable.

## Project Structure

```text
.
├── lancedb_data/                    # Pre-indexed LanceDB tables (13 languages) + manifest/report
├── models/
│   └── multilingual-e5-small-onnx/  # Local ONNX embedding model & tokenizer
├── src/
│   ├── main.py                      # FastAPI app & /api/v1 router setup
│   ├── api/
│   │   └── audio_route.py           # WebSocket endpoint, STT/TTS bridging, barge-in, rate limiting
│   ├── schema/
│   │   └── audio_schema.py          # Schema module placeholder
│   └── services/
│       ├── create_embeddings.py     # ONNX Runtime embedding generator
│       ├── fetch_from_vectordb.py   # LanceDB table lookup & top-3 similarity search
│       ├── call_to_groq.py          # Groq streaming client, RAG prompt, retries & guardrails
│       ├── strip_reasoning.py       # Strips <think> and <reasoning> blocks
│       └── token_bucket_algo.py     # Redis Lua DistributedTokenBucket
├── Dockerfile
├── pyproject.toml
└── uv.lock
```

## Prerequisites

- **Python** `>= 3.11`
- **[uv](https://docs.astral.sh/uv/)** (recommended for dependency management)
- **Redis** (optional in local dev since rate limiting fails open on connection errors, required in production for distributed rate limiting)
- **Sarvam AI API key** (STT & TTS WebSockets)
- **Groq API key** (LLM inference)

## Configuration

Create a `.env` file in the project root (never commit `.env`):

```dotenv
SARVAM_API_KEY=your-sarvam-api-key
GROQ_API_KEY=your-groq-api-key
REDIS_URL=redis://localhost:6379/0
```

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `SARVAM_API_KEY` | Yes | — | Sent as `Api-Subscription-Key` header to Sarvam STT and TTS WebSockets. |
| `GROQ_API_KEY` | Yes | — | Used to initialize the Groq client on startup. |
| `REDIS_URL` | No | `redis://localhost:6379/0` | Redis connection URL for IP-based token bucket rate limiting. |

## Running Locally

```bash
# Install dependencies from uv.lock
uv sync

# Start the development server
uv run uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

Verify the server is running:

```bash
curl http://localhost:8000/
# {"msg":"api's base url strts frm /api/v1"}
```

## Docker

The `Dockerfile` uses `python:3.11-slim-bookworm` with `libgomp1` (required by ONNX Runtime) and `uv sync --frozen --no-cache`:

```bash
docker build -t voice-ai-backend .
docker run --rm --env-file .env -p 8000:8000 voice-ai-backend
```

Set `PORT` to override the default listening port (`8000`), and ensure `REDIS_URL` points to a Redis instance reachable from inside the container.

## WebSocket API

Connect to:

```text
ws://<host>:8000/api/v1/ws/{lang}
```

- `{lang}` is forwarded to Sarvam STT/TTS as `language_code` and used as the LanceDB table name for retrieval.
- Supported tables currently present in `lancedb_data/`:
  `as-IN`, `bn-IN`, `gu-IN`, `hi-IN`, `kn-IN`, `ml-IN`, `mr-IN`, `or-IN`, `pa-IN`, `sa-IN`, `ta-IN`, `te-IN`, `ur-IN`.

### Client -> Server

- Send microphone audio as **binary WebSocket frames** in a format accepted by the Sarvam real-time STT WebSocket.

### Server -> Client

The server sends **JSON text frames** for status/transcripts and **binary frames** for TTS audio:

| Payload / Frame | Direction | Description |
| --- | --- | --- |
| Raw Sarvam STT JSON events | Server -> Client (text) | Forwarded events from Sarvam STT (excluding handled `transcript.final` and active-thinking `transcript.partial`). |
| `{"event": "llm.response", "text": "..."}` | Server -> Client (text) | Cleaned LLM response text before TTS streaming begins. |
| Binary TTS audio chunks | Server -> Client (bytes) | Decoded audio chunks streamed from Sarvam TTS (`speaker: "aditya"`). |
| `{"event": "audio.complete"}` | Server -> Client (text) | Sent after the TTS stream completes for the current turn. |
| `{"event": "audio.interrupt"}` | Server -> Client (text) | Sent when `transcript.partial` cancels an in-flight response; clients should stop/flush queued playback audio. |
| `{"event": "llm.error", "text": "..."}` | Server -> Client (text) | Sent if an unexpected error occurs in the RAG/LLM/TTS pipeline. |

### Rate Limits & Timeouts

- **Frame rate limit:** `60` frames max burst, `30` frames/sec refill per client IP (`rate_limit:{client_ip}`). Exceeding the limit closes the socket with WebSocket code `1008` (`Rate Limit Exceeded`).
- **Inactivity timeout:** If no client audio bytes arrive for `10` seconds while the assistant is idle, the server closes the socket with code `1011` (`Inactivity Timeout`).

## Minimal Client Example

```typescript
const ws = new WebSocket("ws://localhost:8000/api/v1/ws/hi-IN");
ws.binaryType = "arraybuffer";

ws.onmessage = (msg) => {
  if (typeof msg.data === "string") {
    const event = JSON.parse(msg.data);
    if (event.event === "audio.interrupt") {
      // Stop and clear any queued TTS audio playback
    }
    return;
  }
  // msg.data is an ArrayBuffer containing decoded TTS audio
};

function sendAudioFrame(pcmChunk: ArrayBuffer) {
  if (ws.readyState === WebSocket.OPEN) {
    ws.send(pcmChunk);
  }
}
```
