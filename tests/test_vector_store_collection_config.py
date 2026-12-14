"""Verify CommonConfig.get_vector_store reads configured collection_name instead of hardcoding 'rag_docs'."""

from unittest.mock import MagicMock, patch

from config.common_settings import CommonConfig


def test_get_vector_store_reads_configured_collection_name(monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "test-key")

    cfg = CommonConfig()
    assert cfg.config["app"]["models"]["embedding"]["model"] == "BAAI/bge-m3"
    assert cfg.config["app"]["models"]["rerank"]["model"] == "BAAI/bge-reranker-v2-m3"
    assert cfg.config["app"]["embedding"]["vector_store"]["collection_name"] == "rag_docs_bge_m3"
    assert cfg.get_embedding_config("hybrid_indexing.enabled", False) is True

    cfg.get_model = MagicMock(return_value=MagicMock())
    with patch("preprocess.store.hybrid_indexer.ensure_hybrid_collection") as mock_ensure, \
         patch("langchain_qdrant.QdrantVectorStore") as mock_qvs:
        mock_qvs.return_value = MagicMock()
        cfg.get_vector_store()
        mock_ensure.assert_called_once()
        assert mock_qvs.call_args.kwargs["collection_name"] == "rag_docs_bge_m3"
        assert mock_qvs.call_args.kwargs["vector_name"] == "dense"
