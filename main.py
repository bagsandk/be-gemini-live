from fastapi import FastAPI, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os, uuid, datetime as dt
from typing import Optional
from google import genai

class SaveMessageReq(BaseModel):
    session_id: str
    role: str           # "user" | "model"
    text: str
    turn_id: Optional[str] = None
    
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000","http://127.0.0.1:3000"],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise RuntimeError("Set env GOOGLE_API_KEY")
client = genai.Client(api_key=GOOGLE_API_KEY, http_options={"api_version": "v1alpha"})

ALLOWED_MODELS = {
    "gemini-2.5-flash-preview-native-audio-dialog",  # native audio
    "gemini-live-2.5-flash-preview",                 # half-cascade
}
DEFAULT_MODEL = "gemini-2.5-flash-preview-native-audio-dialog"

BASE_SYSTEM_INSTRUCTION = (
    "Kamu asisten ramah. Jawab singkat dan gunakan bahasa yang sama dengan pengguna."
)

class TokenReq(BaseModel):
    model: Optional[str] = None
    systemInstruction: Optional[str] = None

@app.post("/token")
def create_ephemeral_token(req: TokenReq = Body(default=TokenReq())):
    try:
        model = (req.model or DEFAULT_MODEL).strip()
        if model not in ALLOWED_MODELS:
            raise HTTPException(400, f"model '{model}' tidak diizinkan")

        system_instruction = BASE_SYSTEM_INSTRUCTION
        if req.systemInstruction:
            system_instruction += f"\n\nTambahan:\n{req.systemInstruction.strip()}"

        # --- siapkan config yang valid untuk token constraints ---
        cfg = {
            "system_instruction": system_instruction,
            "response_modalities": ["AUDIO"],
            # aktifkan transkripsi input/output (tanpa language_code di sini!)
            "input_audio_transcription": {},
            "output_audio_transcription": {},
            "speech_config": {
                "voice_config": {
                    "prebuilt_voice_config": {"voice_name": "Zephyr"}
                }
            },
        }

        # HANYA untuk half-cascade boleh set language_code
        if model == "gemini-live-2.5-flash-preview":
            cfg["speech_config"]["language_code"] = "id-ID"
        # Untuk native audio JANGAN set language_code (auto-pick bahasa)
        # ref: docs - native audio tidak mendukung set language code.

        now = dt.datetime.now(tz=dt.timezone.utc)
        token = client.auth_tokens.create(
            config={
                "uses": 1,
                "expire_time": now + dt.timedelta(minutes=30),
                "new_session_expire_time": now + dt.timedelta(minutes=2),
                "live_connect_constraints": {
                    "model": model,
                    "config": cfg,
                },
            }
        )
        return {"token": token.name, "session_id": uuid.uuid4().hex}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Failed to mint token: {e}")

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/messages")
def save_message(req: SaveMessageReq):
    if req.role not in ("user", "model"):
        raise HTTPException(400, "role harus 'user' atau 'model'")
    now = dt.datetime.now(tz=dt.timezone.utc).isoformat()
    print(f"[MSG] {now} sid={req.session_id} role={req.role} turn={req.turn_id} text={req.text!r}")
    return {"ok": True}