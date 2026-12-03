"""Zero-downtime Qdrant shadow collection and atomic alias canary/rollback manager."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


class ShadowCollectionManager:
    """Manages Qdrant shadow collections and atomic alias promotion/rollback."""

    def __init__(
        self,
        client: Any,
        alias_name: str = "rag_docs",
        config: Optional[Any] = None,
    ):
        self.client = client
        self.alias_name = alias_name
        self.config = config

    def _get_collection_dense_size(self, collection_name: str) -> Optional[int]:
        try:
            info = self.client.get_collection(collection_name)
        except Exception:
            return None
        params = getattr(getattr(info, "config", None), "params", None)
        vectors = getattr(params, "vectors", None)
        if isinstance(vectors, dict):
            dense_cfg = vectors.get("dense")
            return getattr(dense_cfg, "size", None)
        return getattr(vectors, "size", None)

    def _resolve_dense_size(self, dense_size: Optional[int]) -> int:
        if dense_size is not None:
            return int(dense_size)
        if self.config is not None:
            if hasattr(self.config, "get_embedding_config"):
                for key in ("vector_store.dense_size", "dense_size"):
                    configured = self.config.get_embedding_config(key, None)
                    if configured is not None:
                        return int(configured)
            if hasattr(self.config, "get_model"):
                try:
                    emb = self.config.get_model("embedding")
                    dim = getattr(emb, "dimension", None)
                    if dim is not None:
                        return int(dim)
                    client_obj = getattr(emb, "client", None)
                    if client_obj is not None and hasattr(client_obj, "get_sentence_embedding_dimension"):
                        return int(client_obj.get_sentence_embedding_dimension())
                except Exception:
                    pass
        current_target = self._get_current_alias_target()
        if current_target:
            existing_dim = self._get_collection_dense_size(current_target)
            if existing_dim is not None:
                return int(existing_dim)
        return 1024

    def _get_current_alias_target(self) -> Optional[str]:
        aliases_resp = self.client.get_aliases()
        for alias in getattr(aliases_resp, "aliases", []) or []:
            if getattr(alias, "alias_name", None) == self.alias_name:
                return getattr(alias, "collection_name", None)
        return None

    def _collection_names(self) -> List[str]:
        cols_resp = self.client.get_collections()
        return [
            getattr(c, "name", "")
            for c in (getattr(cols_resp, "collections", []) or [])
            if getattr(c, "name", "")
        ]

    def _validate_target_collection(self, collection_name: str, action: str) -> Optional[str]:
        """Validate target collection exists, is non-empty, has compatible dimensions, and no concrete conflict."""
        if not self.client.collection_exists(collection_name):
            raise ValueError(f"Target collection '{collection_name}' does not exist.")

        info = self.client.get_collection(collection_name)
        points_count = getattr(info, "points_count", 0) or 0
        if points_count <= 0:
            raise ValueError(
                f"Target collection '{collection_name}' is empty (points_count={points_count}); refusing {action}."
            )

        current_target = self._get_current_alias_target()
        if current_target is None and self.client.collection_exists(self.alias_name):
            raise ValueError(
                f"'{self.alias_name}' is a concrete collection, not an alias. "
                f"Cutover required: backfill '{collection_name}', delete concrete '{self.alias_name}', "
                f"then run {action} '{collection_name}'."
            )

        if current_target:
            cur_dim = self._get_collection_dense_size(current_target)
            new_dim = self._get_collection_dense_size(collection_name)
            if cur_dim is not None and new_dim is not None and int(cur_dim) != int(new_dim):
                raise ValueError(
                    f"Vector dimension mismatch for '{collection_name}' ({new_dim} != {cur_dim}); refusing {action}."
                )
        return current_target

    def create_shadow(self, shadow_name: str, dense_size: Optional[int] = None) -> int:
        """Create a named-vector (dense + sparse) shadow collection."""
        from preprocess.store.hybrid_indexer import ensure_hybrid_collection

        resolved_size = self._resolve_dense_size(dense_size)
        ensure_hybrid_collection(self.client, shadow_name, dense_size=resolved_size)
        return resolved_size

    def promote(self, shadow_name: str) -> Dict[str, Any]:
        """Atomically promote shadow_name to self.alias_name after validation."""
        from qdrant_client.http.models import CreateAlias, CreateAliasOperation, DeleteAlias, DeleteAliasOperation

        current_target = self._validate_target_collection(shadow_name, action="promote")

        ops = []
        if current_target is not None:
            ops.append(DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=self.alias_name)))
        ops.append(
            CreateAliasOperation(
                create_alias=CreateAlias(collection_name=shadow_name, alias_name=self.alias_name)
            )
        )
        self.client.update_collection_aliases(change_aliases_operations=ops)
        return {
            "alias": self.alias_name,
            "previous": current_target,
            "current": shadow_name,
        }

    def rollback(self, target_collection: str) -> Dict[str, Any]:
        """Atomically switch self.alias_name back to target_collection after symmetric validation."""
        from qdrant_client.http.models import CreateAlias, CreateAliasOperation, DeleteAlias, DeleteAliasOperation

        current_target = self._validate_target_collection(target_collection, action="rollback")
        ops = []
        if current_target is not None:
            ops.append(DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=self.alias_name)))
        ops.append(
            CreateAliasOperation(
                create_alias=CreateAlias(collection_name=target_collection, alias_name=self.alias_name)
            )
        )
        self.client.update_collection_aliases(change_aliases_operations=ops)
        return {
            "alias": self.alias_name,
            "previous": current_target,
            "current": target_collection,
        }

    def status(self) -> Dict[str, Any]:
        """Return current alias target and available collections."""
        return {
            "alias": self.alias_name,
            "current": self._get_current_alias_target(),
            "collections": self._collection_names(),
        }
