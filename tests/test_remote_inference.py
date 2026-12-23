"""Unit tests for shared remote embedding & reranker clients in doc-preprocess."""

from unittest.mock import MagicMock, patch

from config.common_settings import CommonConfig
from utils.remote_inference import RemoteEmbeddingClient, RemoteRerankerClient


def test_doc_preprocess_remote_embedding_client():
    client = RemoteEmbeddingClient("http://127.0.0.1:8002/", model_name="BAAI/bge-m3")
    resp = MagicMock()
    resp.json.return_value = {"embeddings": [[0.1, 0.2]]}
    resp.raise_for_status.return_value = None

    mock_http = MagicMock()
    mock_http.post.return_value = resp
    mock_http.__enter__.return_value = mock_http

    with patch("utils.remote_inference.httpx.Client", return_value=mock_http):
        assert client.embed_query("chunk text") == [0.1, 0.2]


def test_doc_preprocess_common_config_switches_to_remote(monkeypatch):
    monkeypatch.setenv("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8002")
    monkeypatch.setenv("RERANK_SERVICE_URL", "http://127.0.0.1:8002")

    cfg = CommonConfig()
    embedder = cfg._get_embedding_model()
    reranker = cfg._get_rerank_model()

    assert isinstance(embedder, RemoteEmbeddingClient)
    assert isinstance(reranker, RemoteRerankerClient)
