from langchain_core.vectorstores import VectorStore
from langchain_qdrant import QdrantVectorStore
from langchain_redis import RedisVectorStore
from qdrant_client.http.models import Filter, FieldCondition, MatchValue

from utils.logging_util import logger


class VectorStoreHelper:
    def __init__(self, vector_store: VectorStore, embeddings=None):
        self.vector_store = vector_store
        self.embeddings = embeddings
        self.logger = logger

    def remove_existing_embeddings(self, source: str, source_type: str, checksum: str):
        """Remove existing document embeddings from vector store

        Args:
            source (str): The identifier of the document source
            source_type (str): The type of the document source
            checksum (str): The checksum of the document, used to uniquely identify the document
        """
        try:
            self.logger.info(f"Removing embeddings for source:{source}, type:{source_type}, checksum:{checksum}")
            
            # Check PGVector lazily
            is_pgvector = False
            try:
                from langchain_postgres import PGVector
                is_pgvector = isinstance(self.vector_store, PGVector)
            except ImportError:
                is_pgvector = self.vector_store.__class__.__name__ == "PGVector"

            if isinstance(self.vector_store, RedisVectorStore):
                docs = self.vector_store.search_by_metadata({
                    "source": source,
                    "source_type": source_type,
                    "checksum": checksum
                })
                if docs:
                    self.vector_store.delete([doc.metadata["id"] for doc in docs])

            elif is_pgvector:
                # Create a filter condition for metadata
                filter = {
                    "metadata": {
                        "source": source,
                        "source_type": source_type,
                        "checksum": checksum
                    }
                }
                # Use a dummy vector since we only care about metadata
                dimension = 1536
                if self.embeddings and hasattr(self.embeddings, "dimension"):
                    dimension = self.embeddings.dimension
                dummy_vector = [0.0] * dimension
                docs = self.vector_store.similarity_search_by_vector(
                    embedding=dummy_vector,
                    k=100,  # Adjust based on expected max documents
                    filter=filter
                )
                if docs:
                    self.vector_store.delete([doc.metadata["id"] for doc in docs])

            elif isinstance(self.vector_store, QdrantVectorStore):
                # For Qdrant, use the metadata filter directly
                self.logger.info("Using Qdrant's delete method with metadata filter")

                # Create proper Filter object
                filter = Filter(
                    must=[
                        FieldCondition(
                            key="metadata.source",
                            match=MatchValue(value=source)
                        ),
                        FieldCondition(
                            key="metadata.source_type",
                            match=MatchValue(value=source_type)
                        ),
                        FieldCondition(
                            key="metadata.checksum",
                            match=MatchValue(value=checksum)
                        )
                    ]
                )

                # Get points matching the filter using the client directly
                client = self.vector_store.client
                collection_name = self.vector_store.collection_name
                
                # Use scroll to get matching points with correct parameter name
                scroll_result = client.scroll(
                    collection_name=collection_name,
                    scroll_filter=filter,  # Changed from filter to scroll_filter
                    limit=100  # adjust based on your needs
                )
                
                if scroll_result and scroll_result[0]:
                    # Get point IDs
                    point_ids = [point.id for point in scroll_result[0]]
                    self.logger.info(f"Found {len(point_ids)} matching points")

                    # Delete points by IDs
                    if point_ids:
                        client.delete(
                            collection_name=collection_name,
                            points_selector=point_ids
                        )
                        self.logger.info(f"Deleted {len(point_ids)} points from Qdrant")
                else:
                    self.logger.info("No matching points found to delete")

            else:
                self.logger.warning(f"Unsupported vector store type: {type(self.vector_store)}")

        except Exception as e:
            self.logger.error(f"Error removing embeddings: {str(e)}")
            raise

    def remove_chunks_by_ids(self, chunk_ids: list[str]) -> None:
        """Remove specific chunks by chunk_id/trunk_id for incremental diffing."""
        if not chunk_ids:
            return
        try:
            if isinstance(self.vector_store, QdrantVectorStore):
                from qdrant_client.http.models import MatchAny

                client = self.vector_store.client
                collection_name = self.vector_store.collection_name
                chunk_filter = Filter(
                    should=[
                        FieldCondition(
                            key="metadata.chunk_id",
                            match=MatchAny(any=chunk_ids),
                        ),
                        FieldCondition(
                            key="metadata.trunk_id",
                            match=MatchAny(any=chunk_ids),
                        ),
                    ]
                )
                client.delete(
                    collection_name=collection_name,
                    points_selector=chunk_filter,
                )
            elif hasattr(self.vector_store, "delete"):
                self.vector_store.delete(chunk_ids)
        except Exception as e:
            self.logger.error(f"Error removing chunks by ids: {str(e)}")
            raise
