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

    def _resolve_dense_size(self, dense_size: Optional[int]) -> int:
        if dense_size is not None:
            return int(dense_size)
        if self.config is not None and hasattr(self.config, "get_embedding_config"):
            configured = self.config.get_embedding_config("dense_size", None)
            if configured is not None:
                return int(configured)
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

    def create_shadow(self, shadow_name: str, dense_size: Optional[int] = None) -> int:
        """Create a named-vector (dense + sparse) shadow collection."""
        from preprocess.store.hybrid_indexer import ensure_hybrid_collection

        resolved_size = self._resolve_dense_size(dense_size)
        ensure_hybrid_collection(self.client, shadow_name, dense_size=resolved_size)
        return resolved_size

    def promote(self, shadow_name: str) -> Dict[str, Any]:
        """Atomically promote shadow_name to self.alias_name after validation."""
        from qdrant_client.http.models import CreateAlias, CreateAliasOperation, DeleteAlias, DeleteAliasOperation

        if not self.client.collection_exists(shadow_name):
            raise ValueError(f"Shadow collection '{shadow_name}' does not exist.")

        info = self.client.get_collection(shadow_name)
        points_count = getattr(info, "points_count", 0) or 0
        if points_count <= 0:
            raise ValueError(
                f"Shadow collection '{shadow_name}' is empty (points_count={points_count}); refusing promotion."
            )

        current_target = self._get_current_alias_target()
        if current_target is None and self.client.collection_exists(self.alias_name):
            raise ValueError(
                f"'{self.alias_name}' is a concrete collection, not an alias. "
                f"Cutover required: backfill '{shadow_name}', delete concrete '{self.alias_name}', "
                f"then run promote '{shadow_name}'."
            )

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
        """Atomically switch self.alias_name back to target_collection."""
        from qdrant_client.http.models import CreateAlias, CreateAliasOperation, DeleteAlias, DeleteAliasOperation

        if not self.client.collection_exists(target_collection):
            raise ValueError(f"Rollback target collection '{target_collection}' does not exist.")

        current_target = self._get_current_alias_target()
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
