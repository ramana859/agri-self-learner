from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from sqlmodel import SQLModel, Field, Session, text
from pgvector.sqlalchemy import Vector
from sqlalchemy import Column
from app.database import engine, init_db
from app.engine import vector_engine
from typing import Optional

app = FastAPI(title="Self-Learning Agri AI System", version="1.0.0")

# Fix: Explicitly define the column mapping using SQLAlchemy's Column 
# to prevent SQLModel compilation failure.
class PestKnowledgeNode(SQLModel, table=True):
    __tablename__ = "pest_knowledge_nodes"
    
    id: Optional[int] = Field(default=None, primary_key=True)
    crop_name: str
    pest_label: str
    is_verified: bool = Field(default=False)
    embedding: list = Field(sa_column=Column(Vector(576)))

@app.on_event("startup")
def on_startup():
    init_db()

@app.post("/api/v1/analyze")
async def analyze_and_adapt(
    crop_name: str = Form(...), 
    image: UploadFile = File(...)
):
    image_bytes = await image.read()
    target_vector = vector_engine.execute_vectorization(image_bytes)
    
    DISTANCE_THRESHOLD = 0.30 
    
    with Session(engine) as session:
        raw_query = """
            SELECT id, pest_label, is_verified, embedding <=> :vector_param AS distance 
            FROM pest_knowledge_nodes 
            WHERE LOWER(crop_name) = LOWER(:crop_param)
            ORDER BY embedding <=> :vector_param ASC 
            LIMIT 1;
        """
        
        match = session.execute(
            text(raw_query), 
            {"vector_param": str(target_vector), "crop_param": crop_name}
        ).fetchone()
        
        if match and match.distance <= DISTANCE_THRESHOLD:
            return {
                "recognition_status": "EXISTING_DISEASE_IDENTIFIED",
                "pest_label": match.pest_label,
                "is_verified_by_expert": match.is_verified,
                "similarity_score": round(1.0 - match.distance, 4)
            }
        
        new_anomaly = PestKnowledgeNode(
            crop_name=crop_name.lower(),
            pest_label="Pending Expert Identification",
            is_verified=False,
            embedding=target_vector
        )
        session.add(new_anomaly)
        session.commit()
        session.refresh(new_anomaly)
        
        return {
            "recognition_status": "NEW_ANOMALY_CACHED_FOR_LEARNING",
            "pest_label": "Unknown Disease Structural Signature",
            "assigned_tracking_id": new_anomaly.id,
            "message": "This visual layout is entirely new. Cached for expert feedback."
        }

@app.post("/api/v1/teach")
async def teach_system_anomaly(node_id: int, official_label: str):
    with Session(engine) as session:
        node = session.get(PestKnowledgeNode, node_id)
        if not node:
            raise HTTPException(status_code=404, detail="Anomaly node target not found.")
        
        node.pest_label = official_label
        node.is_verified = True
        session.add(node)
        session.commit()
        
        return {
            "status": "LEARNING_SUCCESSFUL",
            "message": f"Node ID {node_id} now maps dynamically to '{official_label}'."
        }
