"""Unit tests for shared HuggingFace TEI clients in doc-preprocess."""

from unittest.mock import MagicMock, patch

from config.common_settings import CommonConfig
from utils.remote_inference import RemoteEmbeddingClient, RemoteRerankerClient


def test_doc_preprocess_tei_embedding_client():
    client = RemoteEmbeddingClient("http://127.0.0.1:8002/", model_name="BAAI/bge-m3")
    resp = MagicMock()
    resp.json.return_value = [[0.1, 0.2]]
    resp.raise_for_status.return_value = None

    mock_http = MagicMock()
    mock_http.post.return_value = resp
    mock_http.__enter__.return_value = mock_http

    with patch("utils.remote_inference.httpx.Client", return_value=mock_http):
        assert client.embed_query("chunk text") == [0.1, 0.2]
    mock_http.post.assert_called_once_with(
        "http://127.0.0.1:8002/embed",
        json={"inputs": ["chunk text"], "normalize": True},
    )


def test_doc_preprocess_tei_reranker_reorders_scores():
    client = RemoteRerankerClient("http://127.0.0.1:8003", model_name="BAAI/bge-reranker-v2-m3")
    resp = MagicMock()
    resp.json.return_value = [{"index": 1, "score": 0.91}, {"index": 0, "score": 0.22}]
    resp.raise_for_status.return_value = None

    mock_http = MagicMock()
    mock_http.post.return_value = resp
    mock_http.__enter__.return_value = mock_http

    with patch("utils.remote_inference.httpx.Client", return_value=mock_http):
        assert client.compute_score([("q", "d0"), ("q", "d1")]) == [0.22, 0.91]


def test_doc_preprocess_common_config_switches_to_tei(monkeypatch):
    monkeypatch.setenv("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8002")
    monkeypatch.setenv("RERANK_SERVICE_URL", "http://127.0.0.1:8003")

    cfg = CommonConfig()
    embedder = cfg._get_embedding_model()
    reranker = cfg._get_rerank_model()

    assert isinstance(embedder, RemoteEmbeddingClient)
    assert isinstance(reranker, RemoteRerankerClient)
