"""ragctl: Zero-downtime Qdrant shadow collection canary & rollback CLI."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, List, Optional

from config.common_settings import CommonConfig
from preprocess.store.shadow_manager import ShadowCollectionManager


def _build_qdrant_client():
    from qdrant_client import QdrantClient

    url = os.environ.get("QDRANT_URL")
    if not url:
        raise ValueError("QDRANT_URL environment variable is required.")
    api_key = os.environ.get("QDRANT_API_KEY")
    return QdrantClient(url=url, api_key=api_key)


def main(argv: Optional[List[str]] = None, client: Optional[Any] = None) -> int:
    parser = argparse.ArgumentParser(prog="ragctl", description="Qdrant shadow canary & rollback CLI")
    parser.add_argument("--alias", default="rag_docs", help="Qdrant alias name (default: rag_docs)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_create = subparsers.add_parser("create-shadow", help="Create a named-vector shadow collection")
    p_create.add_argument("collection", help="Shadow collection name")
    p_create.add_argument("--dense-size", type=int, default=None, help="Override dense vector size")

    p_promote = subparsers.add_parser("promote", help="Atomically promote shadow collection to alias")
    p_promote.add_argument("collection", help="Shadow collection name")

    p_rollback = subparsers.add_parser("rollback", help="Atomically roll back alias to target collection")
    p_rollback.add_argument("collection", help="Previous collection name")

    subparsers.add_parser("status", help="Show current alias target and collections")

    args = parser.parse_args(argv)
    try:
        qdrant_client = client or _build_qdrant_client()
        config = CommonConfig() if client is None else None
        manager = ShadowCollectionManager(qdrant_client, alias_name=args.alias, config=config)

        if args.command == "create-shadow":
            size = manager.create_shadow(args.collection, dense_size=args.dense_size)
            print(json.dumps({"action": "create-shadow", "collection": args.collection, "dense_size": size}))
        elif args.command == "promote":
            res = manager.promote(args.collection)
            print(json.dumps({"action": "promote", **res}))
        elif args.command == "rollback":
            res = manager.rollback(args.collection)
            print(json.dumps({"action": "rollback", **res}))
        elif args.command == "status":
            res = manager.status()
            print(json.dumps({"action": "status", **res}))
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
