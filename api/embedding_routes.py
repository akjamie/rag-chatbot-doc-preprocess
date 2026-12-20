import traceback
from enum import Enum
import json

import dotenv
from fastapi import APIRouter, Depends, HTTPException, Query, Header, UploadFile, File, Form
from api.auth import get_current_user, require_admin
from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime

from config.common_settings import CommonConfig
from preprocess.index_log import SourceType
from preprocess.doc_index_log_processor import DocEmbeddingsProcessor, DocumentChunk, ChunkListResponse
import os
from pathlib import Path

from preprocess.index_log.index_log_helper import IndexLogHelper
import re
from urllib.parse import unquote

from preprocess.index_log.repositories import IndexLogRepository, IndexEventRepository
from utils.logging_util import logger

from preprocess.loader.loader_factories import DocumentLoaderFactory

router = APIRouter(tags=['pre-process'])

base_config = CommonConfig()
STAGING_PATH = base_config.get_embedding_config("staging_path")

URL_PATTERN = re.compile(
    r'^https?://'  # http:// or https://
    r'(?:(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+[A-Z]{2,6}\.?|'  # domain...
    r'localhost|'  # localhost...
    r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})'  # ...or ip
    r'(?::\d+)?'  # optional port
    r'(?:/?|[/?]\S+)$', re.IGNORECASE)


class EmbeddingRequest(BaseModel):
    source: str
    source_type: SourceType


class EmbeddingResponse(BaseModel):
    message: Optional[str]
    source: str
    source_type: str
    id: Optional[str]

class DocumentCategory(Enum):
    FILE = "file"
    WEB_PAGE = "web_page"
    CONFLUENCE = "confluence"
    KNOWLEDGE_SNIPPET = "knowledge_snippet"


class IndexLogResponse(BaseModel):
    id: str
    source: str
    source_type: str
    status: str
    checksum: str
    created_at: datetime
    created_by: str
    modified_at: datetime
    modified_by: str
    error_message: Optional[str] = None
    owner: Optional[str] = None
    sensitivity: Optional[str] = None
    tier: Optional[int] = None
    certified_by: Optional[str] = None
    certified_date: Optional[datetime] = None
    certification_expiry: Optional[datetime] = None
    supersedes: Optional[str] = None
    acl_groups: Optional[str] = None
    refresh_cron: Optional[str] = None
    labels: List[str] = []


class DocumentMetadataUpdate(BaseModel):
    owner: Optional[str] = None
    sensitivity: Optional[str] = None
    tier: Optional[int] = None
    refresh_cron: Optional[str] = None
    labels: Optional[List[str]] = None


def _parse_labels(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except Exception:
        pass
    return [x.strip() for x in str(raw).split(",") if x.strip()]


def _record_kb_event(
    event_type: str,
    message: str,
    level: str = "INFO",
    log_id: Optional[str] = None,
    source: Optional[str] = None,
    actor: Optional[str] = None,
) -> None:
    try:
        IndexEventRepository(base_config.get_db_manager()).record_event(
            event_type=event_type,
            message=message,
            level=level,
            log_id=log_id,
            source=source,
            actor=actor,
        )
    except Exception as exc:
        logger.warning(f"Failed to record KB event {event_type}: {exc}")


class IndexEventResponse(BaseModel):
    id: str
    log_id: Optional[str] = None
    source: Optional[str] = None
    event_type: str
    level: str
    message: str
    actor: Optional[str] = None
    created_at: datetime


class PaginatedEventsResponse(BaseModel):
    items: List[IndexEventResponse]
    total: int
    page: int
    page_size: int
    retention_days: int = 30


class SearchFilters(BaseModel):
    labels: Optional[List[str]] = None
    tier: Optional[List[int]] = None
    sensitivity: Optional[List[str]] = None
    source_type: Optional[List[str]] = None
    owner: Optional[str] = None
    doc_ids: Optional[List[str]] = None


class SearchRequest(BaseModel):
    query: str
    mode: str = "hybrid"
    top_k: int = 5
    rerank: bool = True
    min_score: float = 0.0
    filters: Optional[SearchFilters] = None
    explain: bool = True


class TextContent(BaseModel):
    content: str
    title: Optional[str] = None


class PaginatedIndexLogResponse(BaseModel):
    items: List[IndexLogResponse]
    total: int
    page: int
    page_size: int
    total_pages: int


@router.post("/docs", response_model=EmbeddingResponse, dependencies=[Depends(require_admin)])
def add_document(
        request: EmbeddingRequest,
        x_user_id: str = Header(...)
):
    try:
        doc_processor = DocEmbeddingsProcessor(base_config.get_model("embedding"), base_config.get_vector_store(),
                                               IndexLogHelper(IndexLogRepository(base_config.get_db_manager())), base_config)
        result = doc_processor.add_index_log(
            source=request.source,
            source_type=request.source_type,
            user_id=x_user_id
        )
        return result
    except Exception as e:
        logger.error(e)
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/docs/{log_id}", dependencies=[Depends(get_current_user)])
def get_document_by_id(log_id: str):
    try:
        doc_processor = DocEmbeddingsProcessor(base_config.get_model("embedding"), base_config.get_vector_store(),
                                               IndexLogHelper(IndexLogRepository(base_config.get_db_manager())), base_config)
        return doc_processor.get_document_by_id(log_id)
    except ValueError as e:
        logger.error(e)
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/docs", response_model=PaginatedIndexLogResponse, dependencies=[Depends(get_current_user)])
def list_documents(
    page: int = Query(1, gt=0),
    page_size: int = Query(10, gt=0),
    search: Optional[str] = None,
    source: Optional[str] = None,
    source_type: Optional[SourceType] = None,
    status: Optional[str] = None,
    created_by: Optional[str] = Query(None),
    from_date: Optional[datetime] = Query(None),
    to_date: Optional[datetime] = Query(None)
):
    try:
        doc_processor = DocEmbeddingsProcessor(
            base_config.get_model("embedding"), 
            base_config.get_vector_store(),
            IndexLogHelper(IndexLogRepository(base_config.get_db_manager())), 
            base_config
        )
        
        # Build filter conditions
        filters = {}
        if search:
            filters['search'] = search
        if source:
            filters['source'] = source
        if source_type:
            filters['source_type'] = source_type.value if hasattr(source_type, 'value') else str(source_type)
        if status:
            filters['status'] = status.upper()
        if created_by:
            filters['created_by'] = created_by
        if from_date:
            filters['created_at_from'] = from_date
        if to_date:
            filters['created_at_to'] = to_date
        
        logger.info(f"Search by filters: {filters}")

        # Get paginated results with total count
        logs, total = doc_processor.index_log_helper.list_logs_with_count(
            page=page,
            page_size=page_size,
            filters=filters
        )

        # Convert IndexLog objects to dictionaries matching IndexLogResponse
        log_responses = [
            IndexLogResponse(
                id=log.id,
                source=log.source,
                source_type=log.source_type,
                status=log.status,
                checksum=log.checksum,
                created_at=log.created_at,
                created_by=log.created_by,
                modified_at=log.modified_at,
                modified_by=log.modified_by,
                error_message=log.error_message,
                owner=log.owner,
                sensitivity=log.sensitivity,
                tier=log.tier,
                certified_by=log.certified_by,
                certified_date=log.certified_date,
                certification_expiry=log.certification_expiry,
                supersedes=log.supersedes,
                acl_groups=log.acl_groups,
                refresh_cron=getattr(log, "refresh_cron", None),
                labels=_parse_labels(getattr(log, "labels", None)),
            ) for log in logs
        ]

        # Calculate total pages
        total_pages = (total + page_size - 1) // page_size

        return PaginatedIndexLogResponse(
            items=log_responses,  # Use the converted responses
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages
        )
        
    except Exception as e:
        logger.error(f'Error:{traceback.format_exc()}')
        raise HTTPException(status_code=500, detail=str(e))


def sanitize_filename(filename: str) -> str:
    """
    Sanitize filename by:
    1. Decoding URL-encoded characters
    2. Removing or replacing special characters
    3. Replacing spaces with underscores
    """
    # Decode URL-encoded characters
    filename = unquote(filename)
    
    # Remove or replace special characters, keeping only alphanumeric, dots, dashes and underscores
    filename = re.sub(r'[^\w\-\.]', '_', filename)
    
    # Replace multiple underscores with single underscore
    filename = re.sub(r'_+', '_', filename)
    
    # Remove leading/trailing underscores
    filename = filename.strip('_')
    
    return filename


@router.post("/docs/upload", response_model=EmbeddingResponse, dependencies=[Depends(require_admin)])
async def upload_document(
    category: DocumentCategory = Form(...),
    file: Optional[UploadFile] = None,
    url: Optional[str] = Form(None),
    content: Optional[str] = Form(None),
    title: Optional[str] = Form(None),
    x_user_id: str = Header(...)
):
    try:
        doc_processor = DocEmbeddingsProcessor(
            base_config.get_model("embedding"),
            base_config.get_vector_store(),
            IndexLogHelper(IndexLogRepository(base_config.get_db_manager())), 
            base_config
        )

        if category == DocumentCategory.KNOWLEDGE_SNIPPET:
            if not content:
                raise HTTPException(
                    status_code=400,
                    detail="Content is required for knowledge snippet"
                )
            
            # Validate content length
            if len(content) > 2000:
                raise HTTPException(
                    status_code=400,
                    detail="Content must be less than 2000 characters"
                )

            # Create a JSON string as source
            snippet_data = {
                "content": content,
                "title": title or "Untitled Snippet",
                "created_at": datetime.now().isoformat()
            }
            source = json.dumps(snippet_data)
            source_type = SourceType.KNOWLEDGE_SNIPPET.value

            # Check if similar content exists to avoid duplicates
            # We use content as a key part of checksum for knowledge snippets
            import hashlib
            content_checksum = hashlib.sha256(source.encode()).hexdigest()
            
            existing_snippets = doc_processor.index_log_helper.find_by_checksum(content_checksum)
            if existing_snippets:
                raise HTTPException(
                    status_code=400,
                    detail="Similar content already exists in the knowledge base"
                )

        elif category == DocumentCategory.FILE:
            if not file:
                raise HTTPException(
                    status_code=400,
                    detail="File is required when category is 'file'"
                )

            # Infer source type from file extension
            file_extension = Path(file.filename).suffix.lower()[1:]  # Remove the dot
            source_type = DocumentLoaderFactory.infer_source_type(file_extension)
            
            if not source_type:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type: {file_extension}"
                )

            # Create staging directory if it doesn't exist
            staging_path = base_config.get_embedding_config()["staging_path"]
            os.makedirs(staging_path, exist_ok=True)
            
            # Generate staging file path with sanitized filename
            safe_filename = sanitize_filename(file.filename)
            staging_file_path = os.path.join(staging_path, safe_filename)

            # check if file already exists in staging
            if os.path.exists(staging_file_path):
                raise HTTPException(
                    status_code=409,
                    detail=f"File with the same name already exists in staging: {staging_file_path}"
                )

            # check if file already exists in archive
            if os.path.exists(os.path.join(base_config.get_embedding_config()["archive_path"], safe_filename)):
                raise HTTPException(
                    status_code=409,
                    detail=f"File with the same name already exists in archive: {os.path.join(base_config.get_embedding_config()['archive_path'], safe_filename)}"
                )
            
            # Save file to staging using async read
            content = await file.read()
            with open(staging_file_path, "wb") as buffer:
                buffer.write(content)

            source = staging_file_path
            source_type = source_type.value  # Convert enum to string

        else:  # WEB_PAGE or CONFLUENCE
            if not url:
                raise HTTPException(
                    status_code=400,
                    detail="URL is required for web page or confluence documents"
                )
            # Add URL validation
            if not URL_PATTERN.match(url):
                raise HTTPException(
                    status_code=400,
                    detail="Invalid URL format. URL must start with http:// or https://"
                )
            source = url
            # Map category to source type
            category_to_source_type = {
                DocumentCategory.WEB_PAGE: SourceType.WEB_PAGE,
                DocumentCategory.CONFLUENCE: SourceType.CONFLUENCE
            }
            source_type = category_to_source_type[category].value

            # check if the source + source type has already existed in index log
            if doc_processor.index_log_helper.find_by_source(source, source_type):
                raise HTTPException(
                    status_code=409,
                    detail=f"Document with source {source} and source type {source_type} already exists"
                )

        # Process the document
        result = doc_processor.add_index_log(
            source=source,
            source_type=source_type,
            user_id=x_user_id
        )
        _record_kb_event(
            "INGEST_QUEUED",
            f"Queued {source_type} document for indexing: {source}",
            level="INFO",
            log_id=getattr(result, "id", None) if not isinstance(result, dict) else result.get("id"),
            source=source,
            actor=x_user_id,
        )
        
        return result

    except HTTPException:
        if category == DocumentCategory.FILE and 'staging_file_path' in locals() and os.path.exists(staging_file_path):
            os.remove(staging_file_path)
        raise
    except Exception as e:
        logger.error(f"Error in upload_document: {str(e)}, stack_trace:{traceback.format_exc()}")
        if category == DocumentCategory.FILE and 'staging_file_path' in locals() and os.path.exists(staging_file_path):
            os.remove(staging_file_path)
        raise HTTPException(status_code=500, detail=str(e))



@router.delete("/docs/{log_id}", dependencies=[Depends(require_admin)])
def delete_document(
    log_id: str,
    x_user_id: str = Header(...)
):
    try:
        doc_processor = DocEmbeddingsProcessor(
            base_config.get_model("embedding"), 
            base_config.get_vector_store(),
            IndexLogHelper(IndexLogRepository(base_config.get_db_manager())), base_config
        )
        
        # 1. Check if document exists
        index_log = doc_processor.get_document_by_id(log_id)
        if not index_log:
            raise HTTPException(
                status_code=404,
                detail=f"Document with id {log_id} not found"
            )
            
        # 2. Remove embedded chunks from vector store
        doc_processor.remove_existing_embeddings(index_log)
        
        # 3. Delete index log
        doc_processor.index_log_helper.delete_by_id(log_id)
        
        return {"message": f"Document {log_id} deleted successfully"}
        
    except Exception as e:
        logger.error(e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/docs/{log_id}/details", dependencies=[Depends(get_current_user)])
def get_document_details(log_id: str):
    """Return document metadata, O(1) Qdrant chunk count, embedding config, and recent events."""
    repo = IndexLogRepository(base_config.get_db_manager())
    doc = repo.find_by_id(log_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document with id {log_id} not found")

    collection_name = base_config.get_embedding_config("vector_store.collection_name", "rag_docs")
    embedding_model = base_config.config.get("app", {}).get("models", {}).get("embedding", {}).get("model", "BAAI/bge-m3")
    hybrid_enabled = bool(base_config.get_embedding_config("hybrid_indexing.enabled", False))
    chunk_count = 0
    try:
        vs = base_config.get_vector_store()
        client = getattr(vs, "client", None)
        if client is not None:
            from qdrant_client.http.models import Filter, FieldCondition, MatchValue
            res = client.count(
                collection_name=collection_name,
                count_filter=Filter(
                    must=[FieldCondition(key="metadata.log_index_id", match=MatchValue(value=log_id))]
                ),
                exact=True,
            )
            chunk_count = int(getattr(res, "count", 0) or 0)
    except Exception as count_err:
        logger.warning(f"Failed to count Qdrant chunks for {log_id}: {count_err}")

    ev_repo = IndexEventRepository(base_config.get_db_manager())
    events, _ = ev_repo.list_events(log_id=log_id, page=1, page_size=10, days=30)

    return {
        "document": IndexLogResponse(
            id=doc.id,
            source=doc.source,
            source_type=doc.source_type,
            status=doc.status,
            checksum=doc.checksum,
            created_at=doc.created_at,
            created_by=doc.created_by,
            modified_at=doc.modified_at,
            modified_by=doc.modified_by,
            error_message=doc.error_message,
            owner=getattr(doc, "owner", None),
            sensitivity=getattr(doc, "sensitivity", None),
            tier=getattr(doc, "tier", None),
            certified_by=getattr(doc, "certified_by", None),
            certified_date=getattr(doc, "certified_date", None),
            certification_expiry=getattr(doc, "certification_expiry", None),
            supersedes=getattr(doc, "supersedes", None),
            acl_groups=getattr(doc, "acl_groups", None),
            refresh_cron=getattr(doc, "refresh_cron", None),
            labels=_parse_labels(getattr(doc, "labels", None)),
        ),
        "embedding": {
            "collection_name": collection_name,
            "embedding_model": embedding_model,
            "hybrid_enabled": hybrid_enabled,
            "vector_schema": "dense (1024, Cosine) + sparse" if hybrid_enabled else "dense (Cosine)",
            "chunk_count": chunk_count,
        },
        "recent_events": [
            IndexEventResponse(
                id=e.id,
                log_id=e.log_id,
                source=e.source,
                event_type=e.event_type,
                level=e.level,
                message=e.message,
                actor=e.actor,
                created_at=e.created_at,
            )
            for e in events
        ],
    }


@router.get("/docs/{log_id}/chunks", response_model=ChunkListResponse, dependencies=[Depends(get_current_user)])
def get_document_chunks(
    log_id: str,
    page: int = Query(1, gt=0),
    page_size: int = Query(10, gt=0),
    x_user_id: str = Header(...)
):
    try:
        doc_processor = DocEmbeddingsProcessor(
            base_config.get_model("embedding"),
            base_config.get_vector_store(),
            IndexLogHelper(IndexLogRepository(base_config.get_db_manager())), base_config
        )
        
        return doc_processor.get_document_chunks(
            log_id=log_id,
            page=page,
            page_size=page_size
        )

    except ValueError as e:
        logger.error(f"Error retrieving document chunks: {str(e)}")
        raise HTTPException(
            status_code=404,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Error retrieving document chunks: {str(e)}\nStacktrace:\n{traceback.format_exc()}")
        raise HTTPException(
            status_code=500,
            detail={
                "error_message": str(e),
                "error_code": "INTERNAL_SERVER_ERROR"
            }
        )


@router.post("/docs/{log_id}/refresh", dependencies=[Depends(require_admin)])
def refresh_document(
    log_id: str,
    x_user_id: str = Header(default="admin")
):
    """Queue an existing document for immediate re-indexing / refresh."""
    from datetime import UTC
    from preprocess.index_log import Status
    repo = IndexLogRepository(base_config.get_db_manager())
    existing = repo.find_by_id(log_id)
    if not existing:
        raise HTTPException(status_code=404, detail=f"Document with id {log_id} not found")
    # Purge stale Qdrant points for this document before re-indexing
    try:
        vs = base_config.get_vector_store()
        if hasattr(vs, "client") and hasattr(vs, "collection_name"):
            from qdrant_client.http.models import Filter, FieldCondition, MatchValue
            vs.client.delete(
                collection_name=vs.collection_name,
                points_selector=Filter(
                    must=[FieldCondition(key="metadata.log_index_id", match=MatchValue(value=log_id))]
                ),
            )
    except Exception as purge_err:
        logger.warning(f"Failed to purge old Qdrant points on refresh for {log_id}: {purge_err}")
    existing.status = Status.PENDING.value
    existing.modified_at = datetime.now(UTC)
    existing.modified_by = x_user_id
    existing.error_message = None
    repo.save(existing)
    _record_kb_event(
        "REFRESH_QUEUED",
        f"Manual refresh queued for {existing.source}",
        level="INFO",
        log_id=log_id,
        source=existing.source,
        actor=x_user_id,
    )
    return {"message": f"Document {log_id} queued for refresh", "id": log_id, "status": existing.status}


@router.patch("/docs/{log_id}/metadata", response_model=IndexLogResponse, dependencies=[Depends(require_admin)])
def update_document_metadata(
    log_id: str,
    payload: DocumentMetadataUpdate,
    x_user_id: str = Header(default="admin")
):
    """Update governance & cron refresh metadata for a KB document."""
    from datetime import UTC
    repo = IndexLogRepository(base_config.get_db_manager())
    existing = repo.find_by_id(log_id)
    if not existing:
        raise HTTPException(status_code=404, detail=f"Document with id {log_id} not found")
    if payload.owner is not None:
        existing.owner = payload.owner
    if payload.sensitivity is not None:
        existing.sensitivity = payload.sensitivity
    if payload.tier is not None:
        existing.tier = payload.tier
    if payload.refresh_cron is not None:
        cron_val = payload.refresh_cron.strip()
        if cron_val and existing.source_type not in {SourceType.WEB_PAGE.value, SourceType.CONFLUENCE.value}:
            raise HTTPException(
                status_code=400,
                detail="Cron refresh is only supported for web_page and confluence sources."
            )
        existing.refresh_cron = cron_val or None
    if payload.labels is not None:
        cleaned_labels = [str(x).strip() for x in payload.labels if str(x).strip()]
        existing.labels = json.dumps(cleaned_labels)
    existing.modified_at = datetime.now(UTC)
    existing.modified_by = x_user_id
    saved = repo.save(existing)
    _record_kb_event(
        "METADATA_UPDATED",
        f"Updated metadata/labels for {saved.source}",
        level="INFO",
        log_id=log_id,
        source=saved.source,
        actor=x_user_id,
    )
    return IndexLogResponse(
        id=saved.id,
        source=saved.source,
        source_type=saved.source_type,
        status=saved.status,
        checksum=saved.checksum,
        created_at=saved.created_at,
        created_by=saved.created_by,
        modified_at=saved.modified_at,
        modified_by=saved.modified_by,
        error_message=saved.error_message,
        owner=saved.owner,
        sensitivity=saved.sensitivity,
        tier=saved.tier,
        certified_by=saved.certified_by,
        certified_date=saved.certified_date,
        certification_expiry=saved.certification_expiry,
        supersedes=saved.supersedes,
        acl_groups=saved.acl_groups,
        refresh_cron=getattr(saved, "refresh_cron", None),
        labels=_parse_labels(getattr(saved, "labels", None)),
    )


@router.get("/events", response_model=PaginatedEventsResponse, dependencies=[Depends(get_current_user)])
def list_events(
    page: int = Query(1, gt=0),
    page_size: int = Query(20, gt=0, le=100),
    log_id: Optional[str] = None,
    level: Optional[str] = None,
    event_type: Optional[str] = None,
    days: int = Query(30, ge=1, le=30),
):
    """List structured KB ingestion/governance events (30-day retention)."""
    repo = IndexEventRepository(base_config.get_db_manager())
    items, total = repo.list_events(
        page=page,
        page_size=page_size,
        log_id=log_id,
        level=level,
        event_type=event_type,
        days=days,
    )
    return PaginatedEventsResponse(
        items=[
            IndexEventResponse(
                id=ev.id,
                log_id=ev.log_id,
                source=ev.source,
                event_type=ev.event_type,
                level=ev.level,
                message=ev.message,
                actor=ev.actor,
                created_at=ev.created_at,
            )
            for ev in items
        ],
        total=total,
        page=page,
        page_size=page_size,
        retention_days=30,
    )


@router.post("/search", dependencies=[Depends(get_current_user)])
def search_knowledge_base(payload: SearchRequest):
    """Read-only KB retrieval endpoint supporting hybrid, semantic, sparse, rerank, and label filters."""
    import time
    import zlib
    from collections import Counter

    started = time.perf_counter()
    query_text = (payload.query or "").strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="query must not be empty")

    mode = (payload.mode or "hybrid").lower()
    if mode not in {"hybrid", "semantic", "sparse"}:
        raise HTTPException(status_code=400, detail="mode must be 'hybrid', 'semantic', or 'sparse'")

    top_k = max(1, min(int(payload.top_k or 5), 50))
    candidate_k = top_k * 4 if payload.rerank else top_k * 2

    vector_store = base_config.get_vector_store()
    if not (hasattr(vector_store, "client") and hasattr(vector_store, "collection_name")):
        raise HTTPException(status_code=501, detail="Search endpoint requires Qdrant vector store")

    from qdrant_client.models import (
        Filter,
        FieldCondition,
        MatchAny,
        MatchValue,
        Prefetch,
        FusionQuery,
        Fusion,
        SparseVector,
    )

    must_conditions = []
    f = payload.filters
    if f:
        if f.source_type:
            must_conditions.append(FieldCondition(key="metadata.source_type", match=MatchAny(any=f.source_type)))
        if f.tier:
            must_conditions.append(FieldCondition(key="metadata.tier", match=MatchAny(any=f.tier)))
        if f.sensitivity:
            must_conditions.append(FieldCondition(key="metadata.sensitivity", match=MatchAny(any=f.sensitivity)))
        if f.owner:
            must_conditions.append(FieldCondition(key="metadata.owner", match=MatchValue(value=f.owner)))
        if f.doc_ids:
            must_conditions.append(FieldCondition(key="metadata.doc_id", match=MatchAny(any=f.doc_ids)))

    q_filter = Filter(must=must_conditions) if must_conditions else None
    client = vector_store.client
    collection_name = vector_store.collection_name

    # Inspect collection vector schema (named dense/sparse vs unnamed single dense vector)
    has_named_dense = False
    has_named_sparse = False
    try:
        col_info = client.get_collection(collection_name)
        params = getattr(getattr(col_info, "config", None), "params", None)
        vectors_cfg = getattr(params, "vectors", None)
        sparse_cfg = getattr(params, "sparse_vectors", None)
        has_named_dense = isinstance(vectors_cfg, dict) and "dense" in vectors_cfg
        has_named_sparse = isinstance(sparse_cfg, dict) and "sparse" in sparse_cfg
    except Exception:
        pass

    def _build_sparse(text_val: str) -> SparseVector:
        if has_named_sparse:
            try:
                from preprocess.store.hybrid_indexer import BGEM3HybridEncoder
                global _HYBRID_ENCODER
                if "_HYBRID_ENCODER" not in globals() or _HYBRID_ENCODER is None:
                    _HYBRID_ENCODER = BGEM3HybridEncoder()
                encoded = _HYBRID_ENCODER.encode_chunks([text_val])
                if encoded and encoded[0].get("sparse"):
                    sp = encoded[0]["sparse"]
                    return SparseVector(indices=sp["indices"], values=sp["values"])
            except Exception as enc_err:
                logger.warning(f"BGEM3HybridEncoder sparse fallback: {enc_err}")
        tokens = [t for t in re.findall(r"\w+", text_val.lower()) if t]
        counts = Counter(tokens)
        indices, values = [], []
        for tok, cnt in counts.items():
            idx = zlib.crc32(tok.encode("utf-8")) & 0x7FFFFFFF
            indices.append(idx)
            values.append(float(cnt))
        return SparseVector(indices=indices, values=values)

    def _lexical_score(q_tokens: List[str], content: str) -> float:
        if not q_tokens or not content:
            return 0.0
        c_lower = content.lower()
        matches = sum(1 for tok in q_tokens if tok in c_lower)
        return matches / len(q_tokens)

    dense_vec = None
    if mode in {"semantic", "hybrid"} or not has_named_sparse:
        embedder = base_config.get_model("embedding")
        dense_vec = embedder.embed_query(query_text)

    if mode == "semantic":
        q_kwargs = {
            "collection_name": collection_name,
            "query": dense_vec,
            "query_filter": q_filter,
            "limit": candidate_k,
            "with_payload": True,
        }
        if has_named_dense:
            q_kwargs["using"] = "dense"
        points = client.query_points(**q_kwargs).points
    elif mode == "sparse" and has_named_sparse:
        sparse_vec = _build_sparse(query_text)
        points = client.query_points(
            collection_name=collection_name,
            query=sparse_vec,
            using="sparse",
            query_filter=q_filter,
            limit=candidate_k,
            with_payload=True,
        ).points
    elif mode == "hybrid" and has_named_dense and has_named_sparse:
        sparse_vec = _build_sparse(query_text)
        points = client.query_points(
            collection_name=collection_name,
            prefetch=[
                Prefetch(query=dense_vec, using="dense", limit=candidate_k, filter=q_filter),
                Prefetch(query=sparse_vec, using="sparse", limit=candidate_k, filter=q_filter),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=candidate_k,
            with_payload=True,
        ).points
    else:
        # Unnamed dense collection fallback: query dense + blend/rank with lexical token overlap
        q_kwargs = {
            "collection_name": collection_name,
            "query": dense_vec,
            "query_filter": q_filter,
            "limit": max(candidate_k * 2, 20),
            "with_payload": True,
        }
        if has_named_dense:
            q_kwargs["using"] = "dense"
        points = client.query_points(**q_kwargs).points
        q_tokens = [t for t in re.findall(r"\w+", query_text.lower()) if t]
        if mode == "sparse":
            for pt in points:
                content = (pt.payload or {}).get("page_content", "")
                pt.score = _lexical_score(q_tokens, content)
            points = [pt for pt in points if (pt.score or 0) > 0]
            points.sort(key=lambda p: p.score or 0.0, reverse=True)
        elif mode == "hybrid":
            for pt in points:
                content = (pt.payload or {}).get("page_content", "")
                lex = _lexical_score(q_tokens, content)
                pt.score = 0.7 * float(pt.score or 0.0) + 0.3 * lex
            points.sort(key=lambda p: p.score or 0.0, reverse=True)
        points = points[:candidate_k]

    # Attach labels from IndexLog, deduplicate identical chunks, and apply label post-filter
    import hashlib
    repo = IndexLogRepository(base_config.get_db_manager())
    logs_cache = {}
    hits = []
    seen_chunk_keys = set()
    required_labels = set(f.labels) if (f and f.labels) else set()

    for pt in points:
        pt_payload = pt.payload or {}
        meta = pt_payload.get("metadata", {}) or {}
        doc_id = meta.get("log_index_id") or meta.get("doc_id")
        content = pt_payload.get("page_content", "") or ""
        dedup_key = (
            doc_id or meta.get("source", ""),
            hashlib.sha1(content.strip().encode("utf-8")).hexdigest(),
        )
        if dedup_key in seen_chunk_keys:
            continue
        seen_chunk_keys.add(dedup_key)
        if doc_id and doc_id not in logs_cache:
            logs_cache[doc_id] = repo.find_by_id(doc_id)
        log_row = logs_cache.get(doc_id)
        doc_labels = _parse_labels(getattr(log_row, "labels", None)) if log_row else []
        if required_labels and not required_labels.issubset(set(doc_labels)):
            continue
        vec_score = float(getattr(pt, "score", 0.0) or 0.0)
        hits.append({
            "chunk_id": meta.get("chunk_id") or str(pt.id),
            "doc_id": doc_id,
            "source": meta.get("source", ""),
            "source_type": meta.get("source_type", ""),
            "content": content,
            "labels": doc_labels,
            "vector_score": vec_score,
            "rerank_score": None,
            "score": vec_score,
            "metadata": meta,
        })

    if payload.rerank and hits:
        try:
            import math
            reranker = base_config.get_model("rerank")
            pairs = [[query_text, h["content"]] for h in hits]
            try:
                scores = reranker.compute_score(pairs, normalize=True)
            except TypeError:
                raw_scores = reranker.compute_score(pairs)
                if isinstance(raw_scores, (int, float)):
                    raw_scores = [raw_scores]
                scores = [1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, float(s))))) for s in raw_scores]
            if isinstance(scores, (int, float)):
                scores = [scores]
            for h, r_score in zip(hits, scores):
                val = max(0.0, min(1.0, float(r_score)))
                h["rerank_score"] = val
                h["score"] = val
            hits.sort(key=lambda x: x["score"], reverse=True)
        except Exception as rerank_err:
            logger.warning(f"Rerank skipped in /embedding/search: {rerank_err}")

    if payload.min_score > 0:
        hits = [h for h in hits if h["score"] >= payload.min_score]

    hits = hits[:top_k]
    if not payload.explain:
        for h in hits:
            h.pop("vector_score", None)
            h.pop("rerank_score", None)

    return {
        "query": query_text,
        "mode": mode,
        "rerank": payload.rerank,
        "total_hits": len(hits),
        "timing_ms": round((time.perf_counter() - started) * 1000, 2),
        "hits": hits,
    }
