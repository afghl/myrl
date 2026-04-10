from __future__ import annotations

import argparse
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a FAISS index for HotpotQA paragraph retrieval.")
    parser.add_argument("--corpus-path", required=True, help="Path to the JSONL corpus exported by preprocess_hotpotqa.py.")
    parser.add_argument("--output-dir", required=True, help="Directory where FAISS index and metadata will be written.")
    parser.add_argument("--model-name", default="intfloat/e5-base-v2", help="SentenceTransformer model name.")
    parser.add_argument("--batch-size", type=int, default=64, help="Embedding batch size.")
    return parser.parse_args()


def _load_documents(corpus_path: Path) -> list[dict]:
    documents = []
    with corpus_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            documents.append(json.loads(line))
    if not documents:
        raise ValueError(f"No documents found in {corpus_path}")
    return documents


def _encode_passages(model: SentenceTransformer, documents: list[dict], batch_size: int) -> np.ndarray:
    passages = [f"passage: {doc['title']}\n{doc['text']}" for doc in documents]
    embeddings = model.encode(
        passages,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return embeddings.astype("float32")


def main() -> None:
    args = parse_args()
    corpus_path = Path(args.corpus_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    documents = _load_documents(corpus_path)
    model = SentenceTransformer(args.model_name)
    embeddings = _encode_passages(model=model, documents=documents, batch_size=args.batch_size)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, str(output_dir / "index.faiss"))
    with (output_dir / "documents.jsonl").open("w", encoding="utf-8") as handle:
        for document in tqdm(documents, desc="write-documents"):
            handle.write(json.dumps(document, ensure_ascii=False) + "\n")

    manifest = {
        "model_name": args.model_name,
        "document_count": len(documents),
        "embedding_dim": int(embeddings.shape[1]),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

