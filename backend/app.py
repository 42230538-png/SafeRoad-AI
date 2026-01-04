from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv 
load_dotenv()
from database import engine, Base
from models.video import Video
from routes.video_routes import router as video_router

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

Base.metadata.create_all(bind=engine)

app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

app.include_router(video_router)

@app.get("/ping")
def ping():
    return {"ok": True}