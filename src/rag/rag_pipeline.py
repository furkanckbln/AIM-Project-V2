import os
import chromadb
from google import genai
from sentence_transformers import SentenceTransformer
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR   = Path(__file__).resolve().parent.parent.parent
CHROMA_DIR = BASE_DIR / "outputs" / "chroma_db"

load_dotenv(BASE_DIR / ".env")

client_ai  = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
embedder   = SentenceTransformer("all-MiniLM-L6-v2")
client_db  = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = client_db.get_collection(name="fraud_cases")


def query(question: str, n_results: int = 5) -> str:
    question_embedding = embedder.encode(question).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=n_results,
    )

    retrieved_docs = "\n\n".join(
        [f"Vaka {i+1}: {doc}" for i, doc in enumerate(results["documents"][0])]
    )

    prompt = f"""Sen bir fraud analiz asistanısın. Aşağıda veritabanından bulunan benzer fraud vakaları verilmiştir.
Bu vakaları kullanarak kullanıcının sorusunu Türkçe olarak yanıtla.

Benzer Fraud Vakaları:
{retrieved_docs}

Soru: {question}

Yanıt:"""

    response = client_ai.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text


if __name__ == "__main__":
    test_questions = [
        "Gece saatlerinde gerçekleşen fraud işlemleri hakkında ne söyleyebilirsin?",
        "En yüksek riskli işlemlerin ortak özellikleri neler?",
        "Yüksek tutarlı fraud işlemlerinde ne gibi bir pattern var?",
    ]

    for q in test_questions:
        print(f"\nSoru: {q}")
        print(f"Cevap: {query(q)}")
        print("-" * 60)