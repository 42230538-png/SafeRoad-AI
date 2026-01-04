from fastapi import APIRouter, UploadFile, File,Depends
from pathlib import Path
import shutil,time
from datetime import datetime,timezone
from database import get_db
from models.video import Video
from sqlalchemy.orm import Session
from services.inference_service import run_inference


# Import AI inference service
from services.inference_service import run_inference

# Create API router
router = APIRouter()

# Base directory (backend/)
BASE_DIR = Path(__file__).resolve().parent.parent

# Define folders
UPLOAD_FOLDER = BASE_DIR / "uploads"
OUTPUT_FOLDER = BASE_DIR / "outputs"

# Create folders if they don't exist
UPLOAD_FOLDER.mkdir(exist_ok=True)
OUTPUT_FOLDER.mkdir(exist_ok=True)


@router.post("/upload_and_process")
async def upload_and_process(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload video, run SafeRoad AI, save result to DB
    """

    upload_path = UPLOAD_FOLDER / file.filename
    output_path = OUTPUT_FOLDER / f"processed_{file.filename}"

    # 1️⃣ Save uploaded video
    with open(upload_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # 2️⃣ Run AI inference
    is_accident = run_inference(upload_path, output_path)

    # 3️⃣ Save result to database
    video_record = Video(
        filename=file.filename,
        output_filename=output_path.name,
        accident=is_accident,
        created_at=datetime.now(timezone.utc)
    )

    db.add(video_record)
    db.commit()
    db.refresh(video_record)

    # 4️⃣ Return response
    return {
        "message": "Video processed successfully",
        "accident": is_accident,
        "notification_sent":is_accident,
        "output_video_url": f"/outputs/{output_path.name}?t={int(time.time())}"
    }