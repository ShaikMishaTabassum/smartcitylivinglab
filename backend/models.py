"""
SQLAlchemy models for SQLite persistence.
"""

import json
from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, Text, DateTime, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

Base = declarative_base()


class Analysis(Base):
    __tablename__ = "analyses"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255), nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)
    quality_score = Column(Integer, nullable=False)
    quality_label = Column(String(20), nullable=False)
    issues_json = Column(Text, nullable=False, default="[]")     # JSON list
    features_json = Column(Text, nullable=False, default="{}")   # JSON dict

    @property
    def issues(self):
        return json.loads(self.issues_json)

    @property
    def features(self):
        return json.loads(self.features_json)

    def to_dict(self):
        return {
            "id": self.id,
            "filename": self.filename,
            "timestamp": self.timestamp.isoformat() + "Z",
            "quality_score": self.quality_score,
            "quality_label": self.quality_label,
            "issues": self.issues,
            "raw_features": self.features,
        }


DATABASE_URL = "sqlite:///./analyses.db"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
