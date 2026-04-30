import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent

FRAUD_CSV   = BASE_DIR / "outputs" / "reports" / "fraud_predictions.csv"
CHROMA_DIR  = BASE_DIR / "outputs" / "chroma_db"

def build():
    df = pd.read_csv(FRAUD_CSV)
    print(f"Yüklenen fraud kaydı: {len(df)}")

    print("Embedding modeli yükleniyor...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    client     = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name="fraud_cases")

    documents = df["explanation"].tolist()
    ids       = [f"fraud_{i}" for i in range(len(documents))]
    metadatas = df[["Amount", "hour", "time_of_day", "amount_category",
                    "risk_group", "fraud_probability"]].to_dict(orient="records")

    metadatas = [{k: str(v) for k, v in m.items()} for m in metadatas]

    embeddings = embedder.encode(documents, show_progress_bar=True).tolist()

    collection.add(
        documents  = documents,
        embeddings = embeddings,
        ids        = ids,
        metadatas  = metadatas,
    )

    print(f"ChromaDB'ye eklenen kayıt: {collection.count()}")
    print(f"Kayıt yolu: {CHROMA_DIR}")

if __name__ == "__main__":
    build()