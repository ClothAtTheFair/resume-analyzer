from pathlib import Path
from sentence_transformers import SentenceTransformer

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

MODEL_PATH = ( 
    Path(__file__).resolve().parent
    / "models"
    / "all-MiniLM-L6-v2"
)

def download_model():
    MODEL_PATH.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {MODEL_ID}...")

    model = SentenceTransformer(MODEL_ID)

    model.save_pretrained(str(MODEL_PATH))

    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    download_model()
