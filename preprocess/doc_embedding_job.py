import hashlib
import json
import os
import shutil
import traceback
from datetime import datetime, UTC, timedelta
from pathlib import Path
from typing import Optional, List

from apscheduler.schedulers.background import BackgroundScheduler
from langchain_core.documents import Document

from config.common_settings import CommonConfig
from preprocess.enrichment.contextual_enricher import ContextualChunkEnricher
from preprocess.governance.kb_governance import (
    compute_freshness_expiry,
    evaluate_quality_gate,
)
from preprocess.index_log import Status, SourceType
from preprocess.index_log.chunk_diff import (
    compute_chunk_diff,
    compute_chunk_hash,
    parse_chunk_hashes,
)
from preprocess.index_log.index_log_helper import IndexLogHelper
from preprocess.index_log.repositories import IndexLogRepository
from preprocess.loader.loader_factories import DocumentLoaderFactory
from preprocess.store.graph_store_helper import GraphStoreHelper
from preprocess.store.hybrid_indexer import BGEM3HybridEncoder, HybridVectorIndexer
from preprocess.store.vector_store_helper import VectorStoreHelper
from utils.id_util import get_id
from utils.lock.distributed_lock_helper import DistributedLockHelper
from utils.lock.repositories import DistributedLockRepository
from utils.logging_util import logger


class DocEmbeddingJob:
    def __init__(self):
        self.graph_store_helper = None
        self.vector_store_helper = None
        self.logger = logger
        self.config = CommonConfig()
        self.embeddings = None
        self.vector_store = None
        self.graph_store = None
        self.index_log_helper = None
        self.distributed_lock_helper = None
        self.scheduler = None

        self.embeddings = self.config.get_model("embedding")
        self.vector_store = self.config.get_vector_store()
        self.vector_store_helper = VectorStoreHelper(self.vector_store, self.embeddings)
        hybrid_enabled = bool(
            self.config.get_embedding_config("hybrid_indexing.enabled", False)
        )
        hybrid_encoder = BGEM3HybridEncoder() if hybrid_enabled else None
        self.hybrid_indexer = HybridVectorIndexer(
            self.vector_store,
            hybrid_encoder=hybrid_encoder,
            hybrid_enabled=hybrid_enabled,
        )

        self.graph_store_enabled = self.config.get_embedding_config("graph_store.enabled", False)

        # Initialize graph store
        if self.graph_store_enabled:
            self.logger.info("Graph store is enabled")
            self.graph_store = self.config.get_graph_store()
            self.graph_store_helper = GraphStoreHelper(self.graph_store, self.config)

        index_log_repo = IndexLogRepository(self.config.get_db_manager())
        self.index_log_helper = IndexLogHelper(index_log_repo)
        self.distributed_lock_helper = DistributedLockHelper(
            DistributedLockRepository(self.config.get_db_manager())
        )

    async def initialize(self):
        """Async initialization of components"""
        try:
            self.scheduler = BackgroundScheduler()
            self.setup_scheduler()
            self.logger.info("DocEmbeddingJob initialized successfully")
            return True
        except Exception as e:
            self.logger.error(f"Failed to initialize DocEmbeddingJob: {str(e)}, stack:{traceback.format_exc()}")
            return False

    def setup_scheduler(self):
        self.scheduler.add_job(
            self.process_pending_documents,
            'interval',
            minutes=1,
            id='process_pending_documents',
            max_instances=1,  # Explicitly set max instances
            coalesce=True  # Combine missed runs into a single run
        )

        self.scheduler.add_job(
            self.scan_input_directory,
            'interval',
            minutes=5,
            id='scan_input_directory',
            max_instances=1,  # Explicitly set max instances
            coalesce=True  # Combine missed runs into a single run
        )

        self.scheduler.add_job(
            self.reset_stalled_documents,
            'interval',
            minutes=10,
            id='reset_stalled_documents',
            max_instances=1,
            coalesce=True
        )

        self.scheduler.start()

    def process_pending_documents(self):
        """Process one pending document at a time with distributed lock"""
        self.logger.info("Processing pending documents")
        if not self.distributed_lock_helper.acquire_lock("process_pending_documents"):
            self.logger.info("Failed to acquire lock, some other pod is processing the job.")
            return

        try:
            logs = self.index_log_helper.get_pending_index_logs()
            if not logs:
                self.logger.info("No pending documents found")
                return
            self.logger.info(f"Found {len(logs)} pending documents")

            for log in logs:
                self.logger.info(f"Processing a document: {log.source_type}:{log.source}")
                try:
                    # Update status to IN_PROGRESS
                    log.status = Status.IN_PROGRESS
                    log.modified_at = datetime.now(UTC)
                    log.error_message = None
                    self.index_log_helper.save(log)

                    # Process document
                    self._process_document(log)

                    source_type = SourceType(log.source_type)
                    if source_type.is_file_based():
                        # Move file to archive folder
                        archive_path = self.config.get_embedding_config()["archive_path"]
                        os.makedirs(archive_path, exist_ok=True)

                        source_file = Path(log.source)
                        archive_file = Path(archive_path) / source_file.name

                        # Move the file
                        shutil.move(str(source_file), str(archive_file))
                        # Update source path in log
                        log.source = str(archive_file).replace('\\', '/')

                    # Update status to COMPLETED
                    log.status = Status.COMPLETED
                    log.modified_at = datetime.now(UTC)
                    log.error_message = None
                    self.index_log_helper.save(log)
                    self._record_event("INGEST_COMPLETED", f"Document indexed successfully: {log.source}", level="INFO", log_id=log.id, source=log.source, actor=log.modified_by)
                    self.logger.info(f"Document processed: {log.source_type}:{log.source}")
                except Exception as e:
                    self.logger.error(f"Error processing document: {log.source} - {str(e)}, stack: {traceback.format_exc()}")
                    log.status = Status.FAILED
                    log.retry_count = (log.retry_count or 0) + 1
                    log.error_message = str(e)
                    log.modified_at = datetime.now(UTC)
                    self.index_log_helper.save(log)
                    self._record_event("INGEST_FAILED", str(e), level="ERROR", log_id=log.id, source=log.source, actor=log.modified_by)
        finally:
            self.distributed_lock_helper.release_lock("process_pending_documents")
        self.logger.info("Finished processing pending documents")

    def _record_event(self, event_type: str, message: str, level: str = "INFO", log_id: str = None, source: str = None, actor: str = None):
        try:
            from preprocess.index_log.repositories import IndexEventRepository
            IndexEventRepository(self.config.get_db_manager()).record_event(
                event_type=event_type,
                message=message,
                level=level,
                log_id=log_id,
                source=source,
                actor=actor,
            )
        except Exception as ev_err:
            self.logger.warning(f"Failed to record KB event {event_type}: {ev_err}")

    def scan_input_directory(self):
        """Scan archive directory for new documents to process"""
        self.logger.info("Scanning input directory for new documents")
        if not self.distributed_lock_helper.acquire_lock("scan_input_directory"):
            self.logger.info("Failed to acquire lock, some other pod is processing the job.")
            return

        try:
            input_path = self.config.get_embedding_config()["input_path"]
            if not os.path.exists(input_path):
                self.logger.info(f"Input directory does not exist: {input_path}")
                return

            for file_name in os.listdir(input_path):
                file_path = os.path.join(input_path, file_name)
                if not os.path.isfile(file_path):
                    continue

                self.logger.info(f"Processing file: {file_name}")

                try:
                    # Determine source type from file extension
                    file_extension = Path(file_name).suffix.lower()[1:]  # Remove the dot
                    source_type = self._get_source_type(file_extension)
                    if not source_type:
                        self.logger.warning(f"Unsupported file type: {file_name}")
                        continue

                    # Calculate checksum
                    checksum = self._calculate_checksum(file_path)

                    # Check if already processed
                    existing_log = self.index_log_helper.find_by_checksum(checksum)
                    if existing_log is not None:
                        # Get archive path
                        archive_path = self.config.get_embedding_config()["archive_path"]
                        staging_path = self.config.get_embedding_config()["staging_path"]

                        # if the file has been indexed
                        if (existing_log.source == os.path.join(staging_path,
                                                                file_name) or existing_log.source == os.path.join(
                            archive_path, file_name)) and existing_log.source_type == source_type:
                            self.logger.info(
                                f"Document has already been indexed: {file_name}, index_log_id: {existing_log.id}")
                            continue
                        else:
                            # move file to staging folder
                            staging_path = self.config.get_embedding_config()["staging_path"]
                            os.makedirs(staging_path, exist_ok=True)
                            stating_file_path = os.path.join(staging_path, file_name)
                            shutil.move(file_path, stating_file_path)
                            self.logger.info(f"Moved file to staging folder: {file_name} for later processing.")

                            # Same content (checksum) but different source or type - update the record
                            existing_log.source = stating_file_path
                            existing_log.source_type = source_type
                            existing_log.modified_at = datetime.now(UTC)
                            existing_log.modified_by = "system"
                            self.index_log_helper.save(existing_log)
                            self.logger.info(
                                f"Updated source information for existing document: {file_name}, index_log_id: {existing_log.id}")
                            continue
                    else:
                        staging_path = self.config.get_embedding_config()["staging_path"]
                        os.makedirs(staging_path, exist_ok=True)
                        stating_file_path = os.path.join(staging_path, file_name)
                        shutil.move(file_path, stating_file_path)

                        # Create new index log
                        self.add_index_log(
                            source=stating_file_path,
                            source_type=source_type,
                            user_id="system"  # System user for automated processing
                        )
                        self.logger.info(f"Added new document for processing: {file_name}")

                except Exception as e:
                    self.logger.error(f"Error processing input file {file_name}: {str(e)}")
                    continue

        finally:
            self.distributed_lock_helper.release_lock("scan_input_directory")

        self.logger.info("Finished scanning input directory for new documents")

    def reset_stalled_documents(self):
        """Reset IN_PROGRESS documents that have been stuck for more than 5 minutes"""
        self.logger.info("Resetting stalled documents")
        if not self.distributed_lock_helper.acquire_lock("reset_stalled_documents"):
            self.logger.debug("Skipping reset_stalled_documents: distributed lock not acquired")
            return

        try:
            stalled_time = datetime.now(UTC) - timedelta(minutes=5)
            logs = self.index_log_helper.get_stalled_index_logs(stalled_time)

            if not logs:
                return

            for log in logs:
                self.logger.warning(f"Resetting stalled document: {log.source} (stuck since {log.modified_at})")
                log.status = Status.PENDING
                log.modified_at = datetime.now(UTC)
                log.modified_by = "system"
                log.error_message = "Reset due to stalled processing"
                self.index_log_helper.save(log)

        finally:
            self.distributed_lock_helper.release_lock("reset_stalled_documents")
        self.logger.info("Finished resetting stalled documents")

    def _calculate_checksum(self, source: str) -> str:
        """Calculate checksum for a document"""
        try:
            with open(source, 'rb') as f:
                return hashlib.sha256(f.read()).hexdigest()
        except Exception as e:
            self.logger.error(f"Error calculating checksum for {source}: {str(e)}")
            raise

    def add_index_log(self, source: str, source_type: str, user_id: str) -> dict:
        """Add a new document to the index log or update existing one"""
        # Calculate checksum from source file
        checksum = self._calculate_checksum(source)

        # Then check by source path
        existing_log = self.index_log_helper.find_by_source(source, source_type)
        if existing_log:
            # Content changed, update existing log
            self.vector_store_helper.remove_existing_embeddings(source, source_type, existing_log.checksum)
            existing_log.checksum = checksum
            existing_log.status = Status.PENDING
            existing_log.modified_at = datetime.now(UTC)
            existing_log.modified_by = user_id
            self.index_log_helper.save(existing_log)
            return {
                "message": "Document updated and queued for processing",
                "id": existing_log.id,
                "source": source,
                "source_type": source_type
            }

        # Create new log
        new_log = self.index_log_helper.create(
            source=source,
            source_type=source_type,
            checksum=checksum,
            status=Status.PENDING,
            user_id=user_id
        )
        return {
            "message": "Document queued for processing",
            "id": new_log.id,
            "source": source,
            "source_type": source_type
        }

    def add_documents_in_batches(self, documents: List[Document], batch_size: int = 10):
        """Add documents to vector store in batches to prevent memory issues"""
        if not documents:
            self.logger.info("No new or modified chunks to index")
            return
        try:
            total_batches = (len(documents) - 1) // batch_size + 1
            indexer = getattr(self, "hybrid_indexer", None)
            for i in range(0, len(documents), batch_size):
                batch = documents[i:i + batch_size]
                current_batch = i // batch_size + 1
                self.logger.info(f"Adding batch {current_batch} of {total_batches} to vector store")
                if indexer is not None:
                    indexer.index_chunks(batch)
                else:
                    self.vector_store.add_documents(batch)
            self.logger.info(f"Successfully added all {len(documents)} documents in {total_batches} batches")
        except Exception as e:
            self.logger.error(f"Error adding documents in batches: {str(e)}, stack: {traceback.format_exc()}")
            raise

    def _process_document(self, log):
        """Process a single document"""
        try:
            self.logger.info(f"Processing document: {log.source_type}:{log.source}")
            # Get appropriate loader
            loader = DocumentLoaderFactory.get_loader(log.source_type)
            splitter = DocumentLoaderFactory.get_spliter(log.source_type)

            # Load document
            documents = loader.load(log.source)

            # generate checksum if its source type is web_page or confluence
            if log.source_type == SourceType.WEB_PAGE.value or log.source_type == SourceType.CONFLUENCE.value:
                log.checksum = self._calculate_checksum_for_url(log, documents)
                self.index_log_helper.save(log)

            if log.source_type == SourceType.KNOWLEDGE_SNIPPET.value:
                log.checksum = hashlib.sha256(log.source.encode()).hexdigest()
                self.index_log_helper.save(log)

            # Initialize archive_file as None
            archive_file = None
            # calc archive path for file-based documents
            if not (log.source_type == SourceType.WEB_PAGE.value or log.source_type == SourceType.CONFLUENCE.value):
                archive_path = self.config.get_embedding_config()["archive_path"]
                os.makedirs(archive_path, exist_ok=True)
                source_file = Path(log.source)
                archive_file = str(Path(archive_path) / source_file.name).replace('\\', '/')

            # Add metadata, and filter out the empty page_content
            parent_docs = [doc for doc in documents if doc.page_content]
            acl_raw = getattr(log, "acl_groups", None)
            if isinstance(acl_raw, list):
                acl_groups = acl_raw
            elif isinstance(acl_raw, str) and acl_raw.strip():
                try:
                    parsed_acl = json.loads(acl_raw)
                    acl_groups = parsed_acl if isinstance(parsed_acl, list) else [str(parsed_acl)]
                except (ValueError, TypeError):
                    acl_groups = [g.strip() for g in acl_raw.split(",") if g.strip()]
            else:
                acl_groups = []

            raw_sensitivity = getattr(log, "sensitivity", None)
            raw_tier = getattr(log, "tier", None)
            tier_val = raw_tier if raw_tier is not None else 3
            gov_meta = {
                "owner": getattr(log, "owner", None),
                "sensitivity": raw_sensitivity,
                "tier": tier_val,
                "acl_groups": acl_groups,
                "supersedes": getattr(log, "supersedes", None),
            }
            if getattr(log, "certification_expiry", None) is None and getattr(log, "certified_date", None) is not None:
                log.certification_expiry = compute_freshness_expiry(gov_meta["tier"], log.certified_date)

            gate_result = evaluate_quality_gate(parent_docs, gov_meta)
            if not gate_result.passed:
                log.status = Status.QUARANTINED
                log.error_message = "; ".join(gate_result.reasons)
                self.index_log_helper.save(log)
                self._record_event("INGEST_QUARANTINED", log.error_message, level="WARNING", log_id=log.id, source=log.source, actor=getattr(log, "modified_by", None) or "system")
                self.logger.warning(f"Document quarantined ({log.source}): {log.error_message}")
                return

            effective_sensitivity = raw_sensitivity or "internal"
            all_child_docs: List[Document] = []
            for doc in parent_docs:
                parent_chunk_id = get_id()
                doc.metadata.update({
                    "source": archive_file if archive_file is not None else log.source,
                    "source_type": log.source_type,
                    "log_index_id": log.id,
                    "doc_id": log.id,
                    "checksum": log.checksum,
                    "trunk_id": parent_chunk_id,
                    "chunk_id": parent_chunk_id,
                    "chunk_type": "parent",
                    "heading_path": doc.metadata.get("heading_path", ""),
                    "page_no": doc.metadata.get("page_no", doc.metadata.get("page")),
                    "content_hash": doc.metadata.get("content_hash") or compute_chunk_hash(doc.page_content),
                    "owner": gov_meta["owner"],
                    "sensitivity": effective_sensitivity,
                    "tier": gov_meta["tier"],
                    "acl_groups": gov_meta["acl_groups"],
                    "status": "INDEXED",
                })

                # Split parent into child chunks without mutating parent_docs
                child_docs = splitter.split_documents([doc])
                for child_doc in child_docs:
                    child_chunk_id = get_id()
                    child_doc.metadata.update(doc.metadata)
                    child_doc.metadata['parent_id'] = parent_chunk_id
                    child_doc.metadata['parent_chunk_id'] = parent_chunk_id
                    child_doc.metadata['trunk_id'] = child_chunk_id
                    child_doc.metadata['chunk_id'] = child_chunk_id
                    child_doc.metadata['chunk_type'] = 'child'
                    child_doc.metadata['content_hash'] = compute_chunk_hash(child_doc.page_content)
                all_child_docs.extend(child_docs)

            documents = parent_docs + all_child_docs

            ctx_enabled = bool(
                self.config.get_embedding_config("contextual_retrieval.enabled", False)
            )
            qgen_enabled = bool(
                self.config.get_embedding_config("question_gen.enabled", False)
            )
            if ctx_enabled or qgen_enabled:
                enricher = getattr(self, "chunk_enricher", None)
                if enricher is None:
                    enrichment_llm = None
                    if hasattr(self.config, "get_model"):
                        for model_key in ("chatllm", "llm"):
                            try:
                                enrichment_llm = self.config.get_model(model_key)
                                if enrichment_llm is not None:
                                    break
                            except Exception as exc:
                                self.logger.debug(f"Enrichment LLM '{model_key}' unavailable: {exc}")
                    enricher = ContextualChunkEnricher(
                        llm=enrichment_llm,
                        contextual_enabled=ctx_enabled,
                        question_gen_enabled=qgen_enabled,
                    )
                enricher.enrich_chunks(documents)
                # Keep diff hash anchored on raw_content so non-deterministic LLM text does not churn unchanged chunks
                for chunk in documents:
                    raw_text = chunk.metadata.get("raw_content", chunk.page_content)
                    chunk.metadata["content_hash"] = compute_chunk_hash(raw_text)

            # Chunk-level diff so unchanged chunks are not re-embedded
            prev_hashes = parse_chunk_hashes(getattr(log, "chunk_hashes", None))
            diff = compute_chunk_diff(prev_hashes, documents)
            if diff.to_delete_ids and hasattr(self.vector_store_helper, "remove_chunks_by_ids"):
                self.vector_store_helper.remove_chunks_by_ids(diff.to_delete_ids)

            # Save only new/modified chunks to vector store in batches
            self.add_documents_in_batches(diff.to_add)
            log.chunk_hashes = json.dumps(diff.new_hashes)

            # Save to graph store if enabled and available
            if self.graph_store_enabled:
                self.logger.info(f"Saving to graph store: {log.source_type}:{log.source}")
                try:
                    self.graph_store_helper.add_document(
                        doc_id=log.id,
                        metadata={
                            "source": archive_file if archive_file is not None else log.source,
                            "source_type": log.source_type,
                            "checksum": log.checksum
                        },
                        chunks=documents
                    )
                    self.logger.info(f"Successfully saved to graph store: {log.source_type}:{log.source}")
                except Exception as e:
                    self.logger.error(f"Error saving to graph store: {str(e)}, stack:{traceback.format_exc()}")
                    # Don't fail the whole process if graph store fails
                    # Just log the error and continue
                    raise e
            else:
                self.logger.info("Graph store is disabled or not available")

            # Clear error message on success
            log.error_message = None
        except Exception as e:
            self.logger.error(f"Error processing document: {str(e)}, stack:{traceback.format_exc()}")
            raise e

    def _calculate_checksum_for_url(self, log, documents) -> str:
        self.logger.info(f"Calculating checksum for URL,{log.source_type}:{log.source}")
        if log.source_type == SourceType.WEB_PAGE.value:
            return hashlib.sha256(documents[0].page_content.encode('utf-8')).hexdigest()
        elif log.source_type == SourceType.CONFLUENCE.value:
            all_docs = []
            for doc in documents:
                doc_info = {
                    'content': doc.page_content,
                    'metadata': doc.metadata
                }
                all_docs.append(doc_info)

            all_docs.sort(key=lambda x: (
                x['metadata'].get('title', ''),
                x['metadata'].get('page_number', 0)
            ))
            combined_content = json.dumps(all_docs, sort_keys=True)
            return hashlib.sha256(combined_content.encode()).hexdigest()
        else:
            return None

    def _get_source_type(self, extension: str) -> Optional[str]:
        """Map file extension to source type"""
        extension_mapping = {
            'pdf': 'pdf',
            'txt': 'text',
            'csv': 'csv',
            'json': 'json',
            'docx': 'docx'
        }
        return extension_mapping.get(extension.lower())
