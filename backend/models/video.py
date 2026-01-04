from sqlalchemy import Column, Integer, String, Boolean, DateTime
from datetime import datetime,timezone
from database import Base

class Video(Base):
    __tablename__ = "videos"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, nullable=False)
    output_filename = Column(String, nullable=False)
    accident = Column(Boolean, default=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))