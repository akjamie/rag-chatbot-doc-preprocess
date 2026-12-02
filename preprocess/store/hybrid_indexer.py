"""Single-pass BGE-M3 dense+sparse hybrid encoder and Qdrant vector indexer."""

from __future__ import annotations

import uuid
import zlib
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document

from utils.logging_util import logger


def _lexical_weights_to_sparse(lexical_weights: Dict[Any, float]) -> Dict[str, List]:
    """Convert FlagEmbedding lexical_weights dict into Qdrant sparse indices & values."""
    indices: List[int] = []
    values: List[float] = []
    for token_id, weight in (lexical_weights or {}).items():
        try:
            idx = int(token_id)
        except (TypeError, ValueError):
            idx = zlib.crc32(str(token_id).encode("utf-8")) & 0x7FFFFFFF
        val = float(weight)
        if val != 0.0:
            indices.append(idx)
            values.append(val)
    return {"indices": indices, "values": values}


def ensure_hybrid_collection(
    client: Any,
    collection_name: str,
    dense_size: int = 1024,
) -> None:
    """Ensure Qdrant collection exists with named 'dense' + 'sparse' vectors and payload indexes."""
    from qdrant_client.http.models import (
        Distance,
        PayloadSchemaType,
        SparseVectorParams,
        VectorParams,
    )

    exists = False
    if hasattr(client, "collection_exists"):
        exists = bool(client.collection_exists(collection_name))

    if exists:
        if hasattr(client, "get_collection"):
            info = client.get_collection(collection_name)
            params = getattr(getattr(info, "config", None), "params", None)
            vectors_cfg = getattr(params, "vectors", None)
            if vectors_cfg is not None and (
                not isinstance(vectors_cfg, dict) or "dense" not in vectors_cfg
            ):
                raise ValueError(
                    f"Qdrant collection '{collection_name}' uses unnamed or incompatible vectors; "
                    "recreate/migrate it with named 'dense' and 'sparse' vectors before enabling hybrid_indexing."
                )
        return

    if hasattr(client, "create_collection"):
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": VectorParams(size=dense_size, distance=Distance.COSINE)
            },
            sparse_vectors_config={"sparse": SparseVectorParams()},
        )
    if hasattr(client, "create_payload_index"):
        for field_name in (
            "metadata.doc_id",
            "metadata.chunk_type",
            "metadata.parent_chunk_id",
            "metadata.status",
        ):
            try:
                client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema=PayloadSchemaType.KEYWORD,
                )
            except Exception as exc:
                logger.debug(f"Payload index skipped for {field_name}: {exc}")


class BGEM3HybridEncoder:
    """Lazy-loading wrapper around FlagEmbedding.BGEM3FlagModel for dense + sparse encoding."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        use_fp16: bool = True,
        model: Optional[Any] = None,
    ):
        self.model_name = model_name
        self.use_fp16 = use_fp16
        self._model = model

    def _get_model(self) -> Any:
        if self._model is None:
            from FlagEmbedding import BGEM3FlagModel

            self._model = BGEM3FlagModel(self.model_name, use_fp16=self.use_fp16)
        return self._model

    def encode_chunks(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Encode a batch of texts once into dense and sparse vectors."""
        if not texts:
            return []
        model = self._get_model()
        outputs = model.encode(
            texts,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        dense_vecs = outputs.get("dense_vecs", [])
        lexical_weights_list = outputs.get("lexical_weights", [])

        encoded: List[Dict[str, Any]] = []
        for idx, _text in enumerate(texts):
            dense = dense_vecs[idx]
            if hasattr(dense, "tolist"):
                dense = dense.tolist()
            sparse_raw = lexical_weights_list[idx] if idx < len(lexical_weights_list) else {}
            encoded.append(
                {
                    "dense": [float(v) for v in dense],
                    "sparse": _lexical_weights_to_sparse(sparse_raw),
                }
            )
        return encoded


class HybridVectorIndexer:
    """Indexes document chunks using named dense+sparse Qdrant vectors or standard VectorStore."""

    def __init__(
        self,
        vector_store: Any,
        hybrid_encoder: Optional[BGEM3HybridEncoder] = None,
        hybrid_enabled: bool = False,
    ):
        self.vector_store = vector_store
        self.hybrid_encoder = hybrid_encoder
        self.hybrid_enabled = hybrid_enabled
        self._collection_verified = False

    def index_chunks(self, chunks: List[Document]) -> int:
        """Index chunks into the configured vector store. Returns number of chunks indexed."""
        if not chunks:
            return 0

        if (
            self.hybrid_enabled
            and self.hybrid_encoder is not None
            and hasattr(self.vector_store, "client")
            and hasattr(self.vector_store, "collection_name")
        ):
            from qdrant_client.http.models import PointStruct, SparseVector

            texts = [chunk.page_content for chunk in chunks]
            vectors = self.hybrid_encoder.encode_chunks(texts)
            if not self._collection_verified and vectors:
                ensure_hybrid_collection(
                    self.vector_store.client,
                    self.vector_store.collection_name,
                    dense_size=len(vectors[0]["dense"]) or 1024,
                )
                self._collection_verified = True

            points = []
            for chunk, vec in zip(chunks, vectors):
                raw_id = str(
                    chunk.metadata.get("chunk_id")
                    or chunk.metadata.get("trunk_id")
                    or uuid.uuid4()
                )
                try:
                    point_id = str(uuid.UUID(raw_id))
                except ValueError:
                    point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, raw_id))

                points.append(
                    PointStruct(
                        id=point_id,
                        vector={
                            "dense": vec["dense"],
                            "sparse": SparseVector(
                                indices=vec["sparse"]["indices"],
                                values=vec["sparse"]["values"],
                            ),
                        },
                        payload={
                            "page_content": chunk.page_content,
                            "metadata": dict(chunk.metadata),
                        },
                    )
                )
            self.vector_store.client.upsert(
                collection_name=self.vector_store.collection_name,
                points=points,
            )
            logger.info(
                f"Upserted {len(points)} hybrid dense+sparse chunks to Qdrant collection "
                f"'{self.vector_store.collection_name}'"
            )
            return len(points)

        self.vector_store.add_documents(chunks)
        return len(chunks)
