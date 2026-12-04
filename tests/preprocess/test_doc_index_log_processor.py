import pytest
from unittest.mock import Mock, patch
from datetime import datetime, UTC
import hashlib

from langchain_core.documents import Document
from langchain_postgres import PGVector
from langchain_redis import RedisVectorStore

from preprocess.doc_index_log_processor import DocEmbeddingsProcessor
from preprocess.index_log import Status, IndexLog, SourceType


@pytest.fixture
def mock_yaml_config():
    return {
        'app': {
            'embedding': {
                'input_path': '/test/input',
                'staging_path': '/test/staging',
                'archive_path': '/test/archive',
                'trunk_size': 1000,
                'overlap': 200,
                'vector_store': {'enabled': False},
                'graph_store': {'enabled': False},
            },
            'models': {
                'embedding': {
                    'type': 'huggingface',
                    'model': 'test-embedding-model'
                }
            }
        }
    }

@pytest.fixture
def mock_common_config(mock_yaml_config):
    with patch('config.common_settings.CommonConfig.load_yaml_file', return_value=mock_yaml_config), \
         patch('config.common_settings.os.path.exists', return_value=True), \
         patch('config.common_settings.dotenv.load_dotenv'), \
         patch('config.common_settings.BASE_DIR', '/test'):
        from config.common_settings import CommonConfig
        return CommonConfig()

@pytest.fixture
def mock_embeddings():
    embeddings = Mock()
    embeddings.dimension = 1536  # Standard OpenAI embedding dimension
    return embeddings

@pytest.fixture
def mock_vector_store():
    store = Mock()
    store.similarity_search_with_score = Mock(return_value=[
        (Document(page_content="test", metadata={"id": "doc1"}), 0.8)
    ])
    store.delete = Mock()
    return store

@pytest.fixture
def mock_index_log_helper():
    helper = Mock()
    helper.find_by_checksum.return_value = None
    helper.find_by_source.return_value = None
    helper.create.return_value = IndexLog(
        id="test_id",
        source="test_source",
        source_type="pdf",
        checksum="test_checksum",
        status=Status.PENDING,
        created_at=datetime.now(UTC),
        modified_at=datetime.now(UTC),
        created_by="test_user",
        modified_by="test_user"
    )
    return helper

@pytest.fixture
def processor(mock_embeddings, mock_vector_store, mock_index_log_helper, mock_common_config):
    return DocEmbeddingsProcessor(mock_embeddings, mock_vector_store, mock_index_log_helper, mock_common_config)

def test_get_source_type():
    assert SourceType('pdf') == SourceType.PDF
    assert SourceType('text') == SourceType.TEXT
    assert SourceType('csv') == SourceType.CSV
    assert SourceType('json') == SourceType.JSON
    assert SourceType('docx') == SourceType.DOCX
    with pytest.raises(ValueError):
        SourceType('unknown')

@patch('builtins.open', create=True)
def test_calculate_checksum(mock_open, processor):
    mock_open.return_value.__enter__.return_value.read.return_value = b'test content'
    expected_checksum = hashlib.sha256(b'test content').hexdigest()
    
    result = processor._calculate_checksum('test_file.pdf', 'pdf')
    assert result == expected_checksum

def test_add_index_log_new_document(processor, mock_index_log_helper):
    with patch.object(processor, '_calculate_checksum') as mock_calc:
        mock_calc.return_value = 'new_checksum'
        
        result = processor.add_index_log(
            source='test_file.pdf',
            source_type='pdf',
            user_id='test_user'
        )
        
        assert result['message'] == 'Document is queued for processing'
        assert result['source'] == 'test_file.pdf'
        assert result['source_type'] == 'pdf'
        mock_index_log_helper.create.assert_called_once()

def test_add_index_log_existing_document(processor, mock_index_log_helper):
    existing_log = IndexLog(
        id="existing_id",
        source="test_file.pdf",
        source_type="pdf",
        checksum="existing_checksum",
        status=Status.COMPLETED,
        created_at=datetime.now(UTC),
        modified_at=datetime.now(UTC),
        created_by="test_user",
        modified_by="test_user"
    )
    mock_index_log_helper.find_by_checksum.return_value = existing_log
    
    with patch.object(processor, '_calculate_checksum') as mock_calc:
        mock_calc.return_value = 'existing_checksum'
        
        result = processor.add_index_log(
            source='test_file.pdf',
            source_type='pdf',
            user_id='test_user'
        )
        
        assert result['message'] == 'Document with same content already exists'
        assert result['source'] == 'test_file.pdf'
        mock_index_log_helper.create.assert_not_called()

def test_remove_existing_embeddings_redis(processor):
    processor.vector_store_helper = Mock()
    log = IndexLog(id="doc-1", source="test_source", source_type="pdf", checksum="test_checksum", status=Status.COMPLETED)
    processor.remove_existing_embeddings(log)
    processor.vector_store_helper.remove_existing_embeddings.assert_called_once_with(
        "test_source", "pdf", "test_checksum"
    )

def test_remove_existing_embeddings_pgvector(processor):
    processor.vector_store_helper = Mock()
    processor.graph_store_enabled = True
    processor.graph_store_helper = Mock()
    log = IndexLog(id="doc-2", source="test_source", source_type="test_type", checksum="test_checksum", status=Status.COMPLETED)
    processor.remove_existing_embeddings(log)
    processor.vector_store_helper.remove_existing_embeddings.assert_called_once_with(
        "test_source", "test_type", "test_checksum"
    )
    processor.graph_store_helper.remove_document.assert_called_once_with("doc-2")

def test_remove_existing_embeddings_unsupported_store(processor):
    unsupported_store = Mock()
    unsupported_store.delete = Mock()
    processor.vector_store_helper.vector_store = unsupported_store
    mock_logger = Mock()
    processor.vector_store_helper.logger = mock_logger
    log = IndexLog(id="doc-3", source="test_source", source_type="pdf", checksum="test_checksum", status=Status.COMPLETED)
    processor.remove_existing_embeddings(log)
    mock_logger.warning.assert_called_once()
    assert "Unsupported vector store type" in mock_logger.warning.call_args[0][0]
    unsupported_store.delete.assert_not_called()

def test_get_document_by_id(processor, mock_index_log_helper):
    expected_log = IndexLog(
        id="test_id",
        source="test_source",
        source_type="pdf",
        checksum="test_checksum",
        status=Status.COMPLETED,
        created_at=datetime.now(UTC),
        modified_at=datetime.now(UTC),
        created_by="test_user",
        modified_by="test_user"
    )
    mock_index_log_helper.find_by_id.return_value = expected_log
    
    result = processor.get_document_by_id("test_id")
    
    assert result == expected_log
    mock_index_log_helper.find_by_id.assert_called_once_with("test_id") 