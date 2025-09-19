from fastapi import FastAPI, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import os, uuid, datetime as dt

from google import genai

# ================== App & CORS ==================
app = FastAPI(title="Cooking Assistant (Function Calling Demo)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000", "http://127.0.0.1:3000",
        "http://localhost:5173", "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================== Google GenAI Client ==================
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise RuntimeError("Set env GOOGLE_API_KEY")
client = genai.Client(api_key=GOOGLE_API_KEY, http_options={"api_version": "v1alpha"})

# Pakai model HALF-CASCADE (mendukung tools)
DEFAULT_MODEL = "gemini-live-2.5-flash-preview"

BASE_SYSTEM_INSTRUCTION = (
    "Kamu adalah asisten masak yang membantu ide menu & resep praktis. "
    "Jika pengguna minta bahan/recipe, gunakan fungsi yang tersedia. "
    "Jawab ringkas dalam bahasa pengguna."
)

# ================== Dummy Recipe Catalog ==================
# Sederhana: bisa kamu ganti/extend sesuka hati
CATALOG: Dict[str, Dict[str, Any]] = {
    "nasi goreng": {
        "servings": 2,
        "ingredients": [
            {"item": "Nasi putih", "qty": "2 piring"},
            {"item": "Telur", "qty": "2 butir"},
            {"item": "Bawang putih cincang", "qty": "2 siung"},
            {"item": "Kecap manis", "qty": "1–2 sdm"},
            {"item": "Garam & lada", "qty": "secukupnya"},
            {"item": "Minyak", "qty": "2 sdm"},
            {"item": "Cabe (opsional)", "qty": "secukupnya"},
        ],
        "steps": [
            "Panaskan minyak, tumis bawang hingga harum.",
            "Masukkan telur, orak-arik.",
            "Masukkan nasi, aduk rata. Tambahkan kecap, garam, lada.",
            "Aduk hingga kering dan wangi, koreksi rasa, angkat.",
        ],
        "notes": "Boleh tambah ayam/udang/saos tiram.",
    },
    "soto ayam": {
        "servings": 3,
        "ingredients": [
            {"item": "Ayam", "qty": "300 g"},
            {"item": "Sereh, daun salam", "qty": "1 batang, 2 lembar"},
            {"item": "Bumbu halus (bawang putih, kemiri, kunyit)", "qty": "secukupnya"},
            {"item": "Garam, gula", "qty": "secukupnya"},
            {"item": "Soun, kol, seledri", "qty": "pelengkap"},
        ],
        "steps": [
            "Rebus ayam hingga empuk; suwir.",
            "Tumis bumbu halus; masukkan ke kuah rebusan bersama sereh & salam.",
            "Beri garam-gula. Sajikan dengan suwiran ayam & pelengkap.",
        ],
        "notes": "Bisa tambah koya & jeruk nipis.",
    },
    "pasta aglio e olio": {
        "servings": 2,
        "ingredients": [
            {"item": "Spaghetti", "qty": "200 g"},
            {"item": "Bawang putih", "qty": "3 siung"},
            {"item": "Minyak zaitun", "qty": "3 sdm"},
            {"item": "Cabai kering/flake", "qty": "secukupnya"},
            {"item": "Garam", "qty": "secukupnya"},
            {"item": "Peterseli (opsional)", "qty": "sedikit"},
        ],
        "steps": [
            "Rebus spaghetti al dente, sisakan sedikit air rebusan.",
            "Iris tipis bawang, tumis pelan di minyak.",
            "Masukkan cabai dan spaghetti, beri sedikit air rebusan.",
            "Aduk rata, garamkan, sajikan dengan peterseli.",
        ],
        "notes": "Tambahkan keju parmesan jika suka.",
    },
}

# ================== Schemas ==================
class TokenReq(BaseModel):
    model: Optional[str] = None
    systemInstruction: Optional[str] = None

class TokenResp(BaseModel):
    token: str
    session_id: str

class GetRecipeReq(BaseModel):
    recipe_name: str

class FindByIngredientsReq(BaseModel):
    ingredients: List[str]


class SaveMessageReq(BaseModel):
    session_id: str
    role: str           # "user" | "model"
    text: str
    turn_id: Optional[str] = None
    
    
# ================== Routes ==================
@app.get("/health")
def health():
    return {"ok": True}

@app.post("/token", response_model=TokenResp)
def create_ephemeral_token(req: TokenReq = Body(default=TokenReq())):
    """
    Mint ephemeral token dgn deklarasi tools:
      - get_recipe_ingredients(recipe_name)
      - find_recipes_by_ingredients(ingredients[])
    FE harus menangkap toolCall lalu memanggil endpoint /tools/... ini,
    dan balas ke sesi dengan sendToolResponse(functionResponses).
    """
    try:
        model = (req.model or DEFAULT_MODEL).strip()
        # Deklarasi tools (JSON schema versi Gemini)
        tools = [{
            "function_declarations": [
                {
                    "name": "get_recipe_ingredients",
                    "description": "Ambil bahan & langkah untuk satu resep.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "recipe_name": {
                                "type": "STRING",
                                "description": "Nama masakan (Indonesia/Inggris). Contoh: 'nasi goreng', 'soto ayam', 'pasta aglio e olio'."
                            }
                        },
                        "required": ["recipe_name"]
                    }
                },
                {
                    "name": "find_recipes_by_ingredients",
                    "description": "Cari resep yang cocok dari daftar bahan yang tersedia.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "ingredients": {
                                "type": "ARRAY",
                                "items": { "type": "STRING" },
                                "description": "Daftar bahan yang kamu punya."
                            }
                        },
                        "required": ["ingredients"]
                    }
                }
            ]
        }]

        system_instruction = BASE_SYSTEM_INSTRUCTION
        if req.systemInstruction:
            system_instruction += f"\n\nTambahan:\n{req.systemInstruction.strip()}"

        now = dt.datetime.now(tz=dt.timezone.utc)
        session_id = uuid.uuid4().hex

        token = client.auth_tokens.create(
            config={
                "uses": 1,
                "expire_time": now + dt.timedelta(minutes=30),
                "new_session_expire_time": now + dt.timedelta(minutes=2),
                "live_connect_constraints": {
                    "model": model,
                    "config": {
                        "system_instruction": system_instruction,
                        # "response_modalities": ["AUDIO"],  # ingin AI bicara juga
                        "tools": tools,
                        "input_audio_transcription": {},
                        "output_audio_transcription": {},
                        "speech_config": {
                            "voice_config": {
                                "prebuilt_voice_config": {"voice_name": "Zephyr"}
                                }
                                },
                    },
                },
            }
        )

        print(f"[TOKEN] {now.isoformat()} session_id={session_id} model={model}")
        return TokenResp(token=token.name, session_id=session_id)

    except Exception as e:
        raise HTTPException(500, f"Failed to mint token: {e}")

# ==== TOOLS (dipanggil FE saat ada toolCall) ====
@app.post("/tools/get_recipe_ingredients")
def tool_get_recipe_ingredients(req: GetRecipeReq):
    name = (req.recipe_name or "").strip().lower()
    print(f"[TOOL] get_recipe_ingredients({name!r})")
    # normalisasi sederhana
    # boleh tambahkan sinonim
    aliases = {
        "nasi goreng": "nasi goreng",
        "fried rice": "nasi goreng",
        "soto": "soto ayam",
        "soto ayam": "soto ayam",
        "aglio e olio": "pasta aglio e olio",
        "pasta aglio e olio": "pasta aglio e olio",
    }
    name = aliases.get(name, name)

    if name in CATALOG:
        data = {"recipe_name": name, **CATALOG[name]}
        return {"ok": True, "data": data}

    # fallback sederhana: cari kemiripan judul
    for key in CATALOG.keys():
        if name in key or key in name:
            data = {"recipe_name": key, **CATALOG[key]}
            return {"ok": True, "data": data}

    return {
        "ok": False,
        "error": f"Resep '{req.recipe_name}' tidak ditemukan. Coba: {', '.join(CATALOG.keys())}"
    }

@app.post("/tools/find_recipes_by_ingredients")
def tool_find_by_ingredients(req: FindByIngredientsReq):
    have = {s.strip().lower() for s in (req.ingredients or []) if s.strip()}
    print(f"[TOOL] find_recipes_by_ingredients({have})")
    if not have:
        return {"ok": False, "error": "List ingredients kosong"}

    # Skor sederhana: jumlah item yang 'match' di daftar bahan resep
    matches = []
    for key, recipe in CATALOG.items():
        ing_names = {i["item"].lower() for i in recipe["ingredients"]}
        score = len(ing_names & have)
        if score > 0:
            matches.append({
                "recipe_name": key,
                "score": score,
                "missing": list(ing_names - have),
                "have": list(ing_names & have),
                "servings": recipe["servings"],
            })

    matches.sort(key=lambda x: x["score"], reverse=True)
    if not matches:
        return {"ok": False, "error": "Belum ketemu yang cocok. Coba bahan lain ya."}
    return {"ok": True, "candidates": matches}

@app.post("/messages")
def save_message(req: SaveMessageReq):
    if req.role not in ("user", "model"):
        raise HTTPException(400, "role harus 'user' atau 'model'")
    now = dt.datetime.now(tz=dt.timezone.utc).isoformat()
    print(f"[MSG] {now} sid={req.session_id} role={req.role} turn={req.turn_id} text={req.text!r}")
    return {"ok": True}