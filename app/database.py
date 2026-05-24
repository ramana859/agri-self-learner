from sqlmodel import SQLModel, create_engine, text

DATABASE_URL = "postgresql://postgres:agri_secure_password@localhost:5432/agri_knowledge_db"

engine = create_engine(DATABASE_URL, echo=False)

def init_db():
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        conn.commit()
    SQLModel.metadata.create_all(engine)
