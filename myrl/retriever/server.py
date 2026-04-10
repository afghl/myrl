from __future__ import annotations

import argparse
import json
from pathlib import Path

import faiss
import numpy as np
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer


class RetrieveRequest(BaseModel):
    query_list: list[str] = Field(min_length=1)
    topk: int = 3


def _load_documents(path: Path) -> list[dict]:
    documents = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            documents.append(json.loads(line))
    return documents


def create_app(index_path: Path, corpus_path: Path, model_name: str, topk: int) -> FastAPI:
    index = faiss.read_index(str(index_path))
    documents = _load_documents(corpus_path)
    model = SentenceTransformer(model_name)
    app = FastAPI(title="myrl-retriever")

    @app.get("/health")
    async def health():
        return {"status": "ok", "documents": len(documents)}

    @app.post("/retrieve")
    async def retrieve(request: RetrieveRequest):
        query_topk = request.topk or topk
        query_embeddings = model.encode(
            [f"query: {query}" for query in request.query_list],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")
        scores, indices = index.search(query_embeddings, query_topk)

        results: list[list[dict]] = []
        for query_index, ranked_indices in enumerate(indices):
            query_results = []
            for rank, doc_index in enumerate(ranked_indices):
                if doc_index < 0:
                    continue
                document = documents[int(doc_index)]
                query_results.append(
                    {
                        "rank": rank + 1,
                        "doc_id": document["doc_id"],
                        "title": document["title"],
                        "text": document["text"],
                        "score": float(scores[query_index][rank]),
                    }
                )
            results.append(query_results)
        return {"results": results}

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve a FAISS-based HTTP retriever for myrl.")
    parser.add_argument("--index-path", required=True, help="Path to index.faiss.")
    parser.add_argument("--corpus-path", required=True, help="Path to documents.jsonl.")
    parser.add_argument("--model-name", default="intfloat/e5-base-v2", help="SentenceTransformer model name.")
    parser.add_argument("--topk", type=int, default=3, help="Default top-k when request omits it.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address.")
    parser.add_argument("--port", type=int, default=8000, help="Bind port.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(
        index_path=Path(args.index_path),
        corpus_path=Path(args.corpus_path),
        model_name=args.model_name,
        topk=args.topk,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

