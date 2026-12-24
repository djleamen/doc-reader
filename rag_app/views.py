"""
Views for the RAG Document Q&A system.

Written by DJ Leamen (2025-2026)
"""

import json
import os
import threading
import time
import logging
from collections import OrderedDict
from typing import Optional

from django.core.files.base import ContentFile
from django.core.files.storage import default_storage
from django.contrib.auth.mixins import LoginRequiredMixin
from django.db.models import Count, Sum
from django.views.decorators.csrf import csrf_protect
from django.views.generic import TemplateView
from rest_framework import status
from rest_framework.decorators import api_view, permission_classes
from rest_framework.exceptions import ParseError
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.views import APIView

from src.rag_engine import ANSWER_GENERATION_MESSAGES, AnswerGenerationError, ConversationalRAG, RAGEngine
from src.vector_store import INDEX_NAME_PATTERN, INDEX_NAME_RULE
from src.config import settings as rag_settings

from .models import Document, DocumentIndex, Query, QuerySession

# Global RAG engine instances (similar to FastAPI implementation). Guarded by
# ``_rag_engines_lock`` so concurrent request threads can't double-build an
# engine or race the delete in ``clear_documents`` — matching the locking
# already applied to ``_conversational_rags`` below.
_rag_engines = {}
_rag_engines_lock = threading.Lock()
# Conversational engines are keyed by ``(session_key, index_name)`` so each
# browser session keeps its own conversation history. Keying by index alone
# let every session that queried the same index share one process-global
# history, leaking prior turns between users. Bounded with an LRU cap so the
# cache cannot grow without limit as sessions accumulate over the process life.
_conversational_rags = OrderedDict()
# Guards every read/mutation of ``_conversational_rags``. The cache is shared
# across request threads, so iterating it (to snapshot or evict) while another
# thread inserts/pops would raise "dictionary changed size during iteration".
_conversational_rags_lock = threading.Lock()
_MAX_CONVERSATIONAL_RAGS = 128
logger = logging.getLogger(__name__)

FILE_PROCESSING_ERROR_MESSAGE = 'An internal error occurred while processing this file.'
NO_TEXT_ERROR_MESSAGE = 'No text could be read. The file may be empty, scanned or damaged.'


def _answer_generation_error_response(error_code: str) -> Response:
    """Return only allowlisted public messages and codes, never exception text."""
    code = error_code if error_code in ANSWER_GENERATION_MESSAGES else 'openai_generation_failed'
    logger.warning("Answer generation unavailable: %s", code)
    return Response({
        'error': ANSWER_GENERATION_MESSAGES[code],
        'error_code': code,
    }, status=status.HTTP_503_SERVICE_UNAVAILABLE)


# Length bounds for the raw-JSON query path. The serializer-backed Azure views
# cap these via CharField (question<=5000, index_name<=255); the classic views
# read them straight from the request and only bounded ``k``, so an oversized
# question was accepted and persisted to a TextField. Mirror the serializer
# bounds here (see QueryRequestSerializer / DocumentUploadSerializer).
_MAX_QUESTION_LENGTH = 5000
_MAX_INDEX_NAME_LENGTH = 255


def _read_query_params(data):
    """Extract and validate ``question``/``index_name`` from a raw-JSON body.

    Shared by the classic query endpoints so their validation stays identical.
    Returns ``(question, index_name, error)`` where ``error`` is a 400
    ``Response`` for a missing/invalid field (or ``None`` when both are
    acceptable). A non-string ``question`` is rejected before ``.strip()`` so a
    JSON null/number/list/object yields 400 rather than an AttributeError (500).
    """
    def bad(message):
        return None, None, Response(
            {'error': message}, status=status.HTTP_400_BAD_REQUEST)

    question = data.get('question', '')
    if not isinstance(question, str):
        return bad('question must be a string')
    question = question.strip()
    if not question:
        return bad('Question is required')
    if len(question) > _MAX_QUESTION_LENGTH:
        return bad(f'question must be at most {_MAX_QUESTION_LENGTH} characters')
    index_name = data.get('index_name', 'default')
    index_error = _index_name_error(index_name)
    if index_error:
        return bad(index_error)
    return question, index_name, None


def _index_name_error(index_name):
    """Return a user-facing message if ``index_name`` can't name an index."""
    if not isinstance(index_name, str) or len(index_name) > _MAX_INDEX_NAME_LENGTH:
        return f'index_name must be a string of at most {_MAX_INDEX_NAME_LENGTH} characters'
    if not INDEX_NAME_PATTERN.fullmatch(index_name):
        return f'Invalid index_name {index_name!r}. {INDEX_NAME_RULE}'
    return None


def _read_query_options(data: dict) -> tuple[Optional[dict], Optional[Response]]:
    """Validate shared retrieval options for both classic query endpoints."""
    try:
        k = int(data.get('k', rag_settings.top_k_results))
    except (TypeError, ValueError):
        return None, Response({'error': 'k must be an integer'}, status=status.HTTP_400_BAD_REQUEST)
    if not 1 <= k <= 20:
        return None, Response({'error': 'k must be between 1 and 20'}, status=status.HTTP_400_BAD_REQUEST)
    return {
        'k': k,
        'include_sources': _coerce_bool(data.get('include_sources', True)),
        'include_scores': _coerce_bool(data.get('include_scores', True)),
    }, None


def _parse_request_data(request):
    """Read JSON or form-encoded payloads into a plain dictionary.

    Uses DRF's parsed ``request.data`` — the raw stream has already been
    consumed by DRF/CSRF handling, so touching ``request.body`` here raises
    ``RawPostDataException``.
    """
    try:
        data = request.data
    except ParseError as exc:
        # DRF's JSONParser raises ParseError for a malformed body, and DRF's
        # own handler would turn that into {"detail": ...} before the callers'
        # JSONDecodeError branch runs — so the endpoint answered malformed
        # JSON with a different error envelope than every other error it
        # returns. Re-raise as the error the callers already handle.
        raise json.JSONDecodeError(
            'Invalid JSON in request body', str(exc), 0) from exc
    if hasattr(data, 'dict'):  # form-encoded QueryDict
        return data.dict()
    # A syntactically valid but non-object body (list, string, number)
    # would otherwise reach ``data.get(...)`` in the callers and raise an
    # uncaught AttributeError (HTTP 500). Reject it as a malformed request
    # so it lands on the existing JSONDecodeError -> 400 handler instead.
    if not isinstance(data, dict):
        raise json.JSONDecodeError('Request body must be a JSON object', str(data), 0)
    return data


def _coerce_bool(value, default=True):
    """Interpret JSON booleans plus common string/number spellings.

    The raw-JSON query path bypasses ``QueryRequestSerializer``'s
    ``BooleanField`` coercion, so a client sending ``"false"`` would otherwise
    be treated as truthy (non-empty string). Normalise those here instead.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ('true', '1', 'yes', 'on')
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def _refresh_index_counts(index):
    """Keep persisted index counters aligned with processed documents."""
    totals = Document.objects.filter(index=index, processed=True).aggregate(
        documents=Count('id'), chunks=Sum('chunk_count'))
    index.document_count = totals['documents']
    index.chunk_count = totals['chunks'] or 0
    index.save(update_fields=['document_count', 'chunk_count', 'updated_at'])


def get_rag_engine(index_name: str = "default"):
    '''
    Get or create RAG engine instance for given index.
    
    :param index_name: Name of the document index
    :return: RAGEngine instance for the specified index
    '''
    # Construct under the lock so construction and invalidation stay ordered:
    # building outside the lock would let clear_documents() pop the cache while
    # an engine that loaded the pre-clear index from disk is still in flight,
    # which would then be cached as stale. Holding the lock across the build also
    # prevents two threads from building duplicate engines for the same key.
    # Construction is infrequent (once per index until it is cleared), so the
    # brief serialisation is an acceptable cost for correctness here.
    with _rag_engines_lock:
        engine = _rag_engines.get(index_name)
        if engine is None:
            engine = RAGEngine(index_name=index_name)
            _rag_engines[index_name] = engine
        return engine


def get_conversational_rag(index_name: str = "default", session_key: Optional[str] = None):
    '''
    Get or create conversational RAG engine instance for a session and index.

    Keying by ``session_key`` keeps each user's conversation history isolated
    instead of sharing one process-global history per index. A missing
    ``session_key`` falls back to a shared key so non-session callers keep
    working.

    :param index_name: Name of the document index
    :param session_key: Session identifier isolating conversation history
    :return: ConversationalRAG instance for the specified session and index
    '''
    cache_key = (session_key, index_name)
    with _conversational_rags_lock:
        engine = _conversational_rags.get(cache_key)
        if engine is not None:
            # Mark as most-recently-used for the LRU eviction order.
            _conversational_rags.move_to_end(cache_key)
            return engine

    # Build outside the lock so a slow engine init doesn't serialise every
    # other cache access, then insert with a double-check in case a concurrent
    # request created the same (session, index) engine meanwhile.
    #
    # Every session's engine shares the per-index engine's DocumentIndex. A
    # private copy would be a snapshot of the index as it was when the session
    # started, so documents uploaded afterwards (uploads go through
    # get_rag_engine) would never be retrieved in conversational mode. Sharing
    # also stops each session loading its own copy of the vector store and the
    # local embedding model.
    shared_index = get_rag_engine(index_name).document_index
    engine = ConversationalRAG(index_name=index_name, document_index=shared_index)
    with _conversational_rags_lock:
        existing = _conversational_rags.get(cache_key)
        if existing is not None:
            # A concurrent request already cached this engine; keep it at the
            # MRU end (as the fast path does) so it isn't evicted early.
            _conversational_rags.move_to_end(cache_key)
            return existing
        # Evict the least-recently-used engine once the cap is reached so the
        # cache cannot grow without bound as sessions accumulate.
        while len(_conversational_rags) >= _MAX_CONVERSATIONAL_RAGS:
            _conversational_rags.popitem(last=False)
        _conversational_rags[cache_key] = engine
        return engine


class IndexView(LoginRequiredMixin, TemplateView):
    '''
    Main web interface view.
    
    Renders the RAG Document Q&A web interface with document indexes,
    recent documents, and supported file formats.
    '''
    template_name = 'rag_app/index.html'

    def get_context_data(self, **kwargs):
        '''
        Get context data for template rendering.
        
        :param kwargs: Additional context arguments
        :return: Template context dictionary
        '''
        context = super().get_context_data(**kwargs)
        context.update({
            'indexes': DocumentIndex.objects.all(),
            # Show the limits the upload endpoint actually enforces, so a
            # changed SUPPORTED_FORMATS / MAX_DOCUMENT_SIZE_MB is reflected.
            'supported_formats': rag_settings.supported_formats_list,
            'max_file_size_mb': rag_settings.max_document_size_mb,
            'default_k': min(max(rag_settings.top_k_results, 1), 20),
        })
        return context


class HomeView(IndexView):
    '''
    Alias for IndexView to match URLs pattern.
    
    Inherits all functionality from IndexView.
    '''
    # Inherits all functionality from IndexView


class DocumentUploadView(APIView):
    '''
    Handle document uploads via API.
    
    Accepts file uploads, processes documents using RAG engine,
    and stores metadata in the database.
    '''

    def post(self, request):
        '''
        Handle document upload via API.
        
        :param request: HTTP request with uploaded files
        :return: JSON response with upload status and results
        '''
        try:
            # Get or create index
            files = request.FILES.getlist('files')
            if not files:
                return Response({
                    'error': 'No files provided'
                }, status=status.HTTP_400_BAD_REQUEST)

            index_name = request.POST.get('index_name', 'default')
            # Validate before get_or_create so a bad name returns a clear 400
            # instead of a stray DocumentIndex row and a generic per-file error.
            index_error = _index_name_error(index_name)
            if index_error:
                return Response({'error': index_error}, status=status.HTTP_400_BAD_REQUEST)

            # Get or create DocumentIndex
            index, _ = DocumentIndex.objects.get_or_create(name=index_name)

            # Process uploaded files
            processed_files = []
            errors = []
            total_chunks = 0

            # Created lazily so validation-only failures (e.g. unsupported
            # file types) do not require the RAG engine dependencies.
            rag_engine = None

            supported_formats = rag_settings.supported_formats_list

            for file in files:
                try:
                    # Validate file
                    max_file_size = rag_settings.max_document_size_mb * 1024 * 1024
                    if file.size > max_file_size:
                        errors.append(f"{file.name}: File too large")
                        continue

                    file_type = file.name.rsplit('.', 1)[-1].lower() if '.' in file.name else ''
                    if file_type not in supported_formats:
                        errors.append(
                            f"{file.name}: Unsupported file type "
                            f"(supported: {', '.join(supported_formats)})"
                        )
                        continue

                    # Save file temporarily. basename guards the storage path
                    # against traversal via a crafted upload filename.
                    safe_name = os.path.basename(file.name)
                    temp_path = default_storage.save(
                        f"temp/{safe_name}",
                        ContentFile(file.read())
                    )
                    file_path = default_storage.path(temp_path)

                    # Create document record
                    document = Document.objects.create(
                        index=index,
                        filename=file.name,
                        original_filename=file.name,
                        file_path=file_path,
                        file_size=file.size,
                        file_type=file_type,
                        chunk_count=0
                    )

                    try:
                        # Process document
                        if rag_engine is None:
                            rag_engine = get_rag_engine(index_name)
                        chunks_added = rag_engine.add_documents([file_path])
                        if not chunks_added:
                            # The engine logs and skips files it can't read.
                            document.processing_error = NO_TEXT_ERROR_MESSAGE
                            document.save()
                            errors.append(f"{file.name}: {NO_TEXT_ERROR_MESSAGE}")
                            continue
                        document.chunk_count = chunks_added
                        document.processed = True
                        document.save()

                        processed_files.append(file.name)
                        total_chunks += chunks_added

                    # Document processing runs third-party code (langchain,
                    # the embeddings client, faiss), which raises its own
                    # exception types — an auth error or a transport error is
                    # neither OSError, ValueError nor RuntimeError. Catching
                    # narrowly let those escape as an unhandled 500 and lose
                    # the per-file error the endpoint is built to report.
                    except Exception as e:  # pylint: disable=broad-except
                        logger.error("Failed to process file %s: %s", file.name, e, exc_info=True)
                        document.processing_error = str(e)
                        document.save()
                        errors.append(f"{file.name}: {FILE_PROCESSING_ERROR_MESSAGE}")

                    finally:
                        # Clean up temp file
                        if default_storage.exists(temp_path):
                            default_storage.delete(temp_path)

                except Exception as e:  # pylint: disable=broad-except
                    # Same rationale as above: one unreadable file must not
                    # abort the whole batch.
                    logger.error("Failed to upload file %s: %s", file.name, e, exc_info=True)
                    errors.append(f"{file.name}: {FILE_PROCESSING_ERROR_MESSAGE}")

            _refresh_index_counts(index)

            return Response({
                'message': f'Processed {len(processed_files)} files successfully',
                'files_processed': processed_files,
                'total_chunks_added': total_chunks,
                'errors': errors
            })

        except (OSError, ValueError, RuntimeError) as e:
            logger.error("Upload failed: %s", e, exc_info=True)
            return Response({
                'error': 'Upload failed due to an internal error'
            }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class QueryView(APIView):
    '''
    Handle document queries.
    
    Processes natural language questions against indexed documents
    and returns relevant answers with source citations.
    '''

    def post(self, request):
        '''Handle document queries.'''
        try:
            data = _parse_request_data(request)

            question, index_name, error = _read_query_params(data)
            if error is not None:
                return error

            options, error = _read_query_options(data)
            if error is not None:
                return error
            k = options['k']
            include_sources = options['include_sources']
            include_scores = options['include_scores']

            # Get index
            try:
                index = DocumentIndex.objects.get(name=index_name)
            except DocumentIndex.DoesNotExist:
                return Response({
                    'error': f'Index "{index_name}" not found'
                }, status=status.HTTP_404_NOT_FOUND)

            # Perform query
            start_time = time.time()
            rag_engine = get_rag_engine(index_name)

            try:
                result = rag_engine.query(
                    question=question,
                    k=k,
                    include_sources=include_sources,
                    include_scores=include_scores
                )
                response_time = time.time() - start_time

                # Save query record
                Query.objects.create(
                    index=index,
                    question=question,
                    answer=result.answer,
                    k_results=k,
                    include_sources=include_sources,
                    include_scores=include_scores,
                    response_time=response_time,
                    context_length=result.metadata.get('context_length', 0),
                    retrieval_count=result.metadata.get('retrieval_count', 0),
                    model_used=result.metadata.get('model_used', '')
                )

                # Prepare response
                response_data = {
                    'query': question,
                    'answer': result.answer,
                    'metadata': result.metadata
                }

                if include_sources and result.source_documents:
                    response_data['source_documents'] = [
                        {
                            'content': doc.page_content,
                            'metadata': doc.metadata
                        } for doc in result.source_documents
                    ]

                if include_scores and hasattr(result, 'confidence_scores'):
                    response_data['confidence_scores'] = result.confidence_scores

                return Response(response_data)

            except AnswerGenerationError as e:
                return _answer_generation_error_response(e.code)
            except (OSError, ValueError, RuntimeError) as e:
                logger.error("Query execution failed: %s", e, exc_info=True)
                return Response({
                    'error': 'An internal server error occurred while running the query.'
                }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

        except json.JSONDecodeError:
            return Response({
                'error': 'Invalid JSON in request body'
            }, status=status.HTTP_400_BAD_REQUEST)
        except (OSError, ValueError, RuntimeError) as e:
            logger.error("Query request handling failed: %s", e, exc_info=True)
            return Response({
                'error': 'An internal server error occurred while handling the query request.'
            }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class ConversationalQueryView(APIView):
    '''
    Handle conversational queries.
    
    Processes queries while maintaining conversation history
    for multi-turn dialogues.
    '''

    def post(self, request):
        '''Handle document queries.'''
        try:
            data = _parse_request_data(request)

            question, index_name, error = _read_query_params(data)
            if error is not None:
                return error

            options, error = _read_query_options(data)
            if error is not None:
                return error

            # Ensure session exists and has a key
            if not request.session.session_key:
                request.session.create()
            session_key = request.session.session_key

            # Get or create session
            try:
                index = DocumentIndex.objects.get(name=index_name)
                query_session, _ = QuerySession.objects.get_or_create(
                    session_key=session_key,
                    index=index,
                    defaults={
                        'user': request.user
                        if request.user.is_authenticated
                        else None,
                    },
                )
                if request.user.is_authenticated and query_session.user_id is None:
                    query_session.user = request.user
                    query_session.save(update_fields=['user', 'updated_at'])
            except DocumentIndex.DoesNotExist:
                return Response({
                    'error': f'Index "{index_name}" not found'
                }, status=status.HTTP_404_NOT_FOUND)

            # Perform conversational query
            start_time = time.time()
            conversational_rag = get_conversational_rag(index_name, session_key)

            try:
                result = conversational_rag.conversational_query(question, **options)
                response_time = time.time() - start_time

                # Save query record
                Query.objects.create(
                    session=query_session,
                    index=index,
                    question=question,
                    answer=result.answer,
                    k_results=options['k'],
                    include_sources=options['include_sources'],
                    include_scores=options['include_scores'],
                    response_time=response_time,
                    context_length=result.metadata.get('context_length', 0),
                    retrieval_count=result.metadata.get('retrieval_count', 0),
                    model_used=result.metadata.get('model_used', '')
                )

                response_data = {
                    'query': question,
                    'answer': result.answer,
                    'metadata': result.metadata,
                    'session_id': str(query_session.id)
                }
                if options['include_sources']:
                    response_data['source_documents'] = [
                        {'content': doc.page_content, 'metadata': doc.metadata}
                        for doc in result.source_documents
                    ]
                if options['include_scores']:
                    response_data['confidence_scores'] = result.confidence_scores
                return Response(response_data)

            except AnswerGenerationError as e:
                return _answer_generation_error_response(e.code)
            except (OSError, ValueError, RuntimeError):
                logger.error("Conversational query failed", exc_info=True)
                return Response({
                    'error': 'An internal server error occurred during the conversational query.'
                }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

        except json.JSONDecodeError:
            return Response({
                'error': 'Invalid JSON in request body'
            }, status=status.HTTP_400_BAD_REQUEST)
        except (OSError, ValueError, RuntimeError):
            logger.error("Request processing failed", exc_info=True)
            return Response({
                'error': 'An internal server error occurred while processing the request.'
            }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@api_view(['GET'])
def index_stats(request):
    '''
    Get index statistics.
    
    :param request: HTTP request with optional index_name parameter
    :return: JSON response with index statistics and metadata
    '''
    try:
        index_name = request.GET.get('index_name', 'default')

        try:
            index = DocumentIndex.objects.get(name=index_name)
        except DocumentIndex.DoesNotExist:
            return Response({
                'error': f'Index "{index_name}" not found'
            }, status=status.HTTP_404_NOT_FOUND)

        recent_queries = Query.objects.filter(index=index)[:5]

        stats = {
            'index_name': index.name,
            'stats': {
                'document_count': index.document_count,
                'chunk_count': index.chunk_count,
                'created_at': index.created_at.isoformat(),
                'updated_at': index.updated_at.isoformat(),
                'recent_documents': [
                    {
                        'filename': doc.original_filename,
                        'uploaded_at': doc.uploaded_at.isoformat(),
                        'chunks': doc.chunk_count
                    } for doc in Document.objects.filter(index=index, processed=True)[:5]
                ],
                'recent_queries': [
                    {
                        'question': (query.question[:100] + '...'
                                     if len(query.question) > 100
                                     else query.question),
                        'created_at': query.created_at.isoformat(),
                        'response_time': query.response_time
                    } for query in recent_queries
                ]
            }
        }

        return Response(stats)

    except (OSError, ValueError, RuntimeError):
        logger.error("Failed to get stats", exc_info=True)
        return Response({
            'error': 'An internal server error occurred while retrieving stats.'
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@csrf_protect
@api_view(['DELETE'])
def clear_conversation(request):
    '''
    Clear conversation history for current session.
    
    :param request: HTTP request with session information
    :return: JSON response with success or error status
    '''
    try:
        session_key = request.session.session_key
        if not session_key:
            return Response({'message': 'No active session found'})

        # Clear conversational RAG memory for THIS session only. Engines are
        # keyed by (session_key, index_name); clearing every cached engine
        # would wipe other sessions' in-memory history — the cross-session
        # leak tracked in #177. Snapshot this session's engines under the
        # shared lock so a concurrent mutation (LRU eviction / clear_documents)
        # can't change the cache size mid-iteration, then clear outside the
        # lock (clear_conversation only touches the engine's own state).
        with _conversational_rags_lock:
            session_engines = [
                engine for key, engine in _conversational_rags.items()
                if key[0] == session_key
            ]
        for conv_rag in session_engines:
            if hasattr(conv_rag, 'clear_conversation'):
                conv_rag.clear_conversation()

        # Delete session queries
        QuerySession.objects.filter(session_key=session_key).delete()

        return Response({'message': 'Conversation cleared successfully'})

    except (OSError, ValueError, RuntimeError):
        logger.error("Failed to clear conversation", exc_info=True)
        return Response({
            'error': 'An internal server error occurred.'
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@csrf_protect
@api_view(['DELETE'])
def clear_documents(request):
    '''
    Clear all documents from an index.
    
    :param request: HTTP request with index_name parameter
    :return: JSON response with deletion status
    '''
    logger_instance = logging.getLogger(__name__)
    try:
        index_name = request.query_params.get(
            'index_name') or request.data.get('index_name', 'default')

        # Get the index
        try:
            index = DocumentIndex.objects.get(name=index_name)
        except DocumentIndex.DoesNotExist:
            return Response({
                'error': f'Index "{index_name}" not found'
            }, status=status.HTTP_404_NOT_FOUND)

        # Clear the RAG engine and vector store
        rag_engine = get_rag_engine(index_name)
        rag_engine.clear_index()

        # Clear RAG engine cache
        with _rag_engines_lock:
            _rag_engines.pop(index_name, None)
        # Conversational engines are keyed by (session_key, index_name); drop
        # every session's engine for this index, not just a single entry.
        # Snapshot and delete under the shared lock so a concurrent get/clear
        # can't change the cache size mid-iteration.
        with _conversational_rags_lock:
            for cache_key in [k for k in _conversational_rags if k[1] == index_name]:
                del _conversational_rags[cache_key]

        # Delete all documents from database
        Document.objects.filter(index=index).delete()

        # Update index stats
        index.document_count = 0
        index.chunk_count = 0
        index.save(update_fields=['document_count', 'chunk_count', 'updated_at'])

        logger_instance.info(
            "Cleared all documents from index '%s'", index_name)

        return Response({
            'message': f'Successfully cleared all documents from index "{index_name}"',
            'index_name': index_name
        })

    except (OSError, ValueError, RuntimeError):
        logger_instance.error("Failed to clear documents", exc_info=True)
        return Response({
            'error': 'Failed to clear documents due to a server error.'
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@api_view(['GET'])
@permission_classes([AllowAny])
def health_check(request):
    '''
    Health check endpoint.
    
    :param request: HTTP request (unused)
    :return: JSON response with service health status
    '''
    # pylint: disable=unused-argument
    payload = {
        'status': 'healthy',
        'message': 'RAG Document Q&A API is running',
    }

    # This endpoint is public (AllowAny). Keep the unauthenticated response a
    # minimal liveness check: only expose index metadata — and only incur the DB
    # query — for authenticated callers, so probes don't leak internal index names
    # or add avoidable load on every request.
    if request.user.is_authenticated:
        payload['indexes'] = [index.name for index in DocumentIndex.objects.only('name')]

    return Response(payload)
