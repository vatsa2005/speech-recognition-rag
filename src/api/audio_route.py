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