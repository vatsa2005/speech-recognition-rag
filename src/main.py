from fastapi import FastAPI, APIRouter

# from api import base
from src.api import audio_route

app = FastAPI()
base_router = APIRouter(prefix="/api/v1")


@app.get("/")
async def root():
    return {"msg": "api's base url strts frm /api/v1"}


# base_router.include_router(base.router)
base_router.include_router(audio_route.router)

app.include_router(base_router)
