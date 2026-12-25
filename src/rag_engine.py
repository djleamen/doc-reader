"""
RAG (Retrieval-Augmented Generation) engine for document Q&A.

Provides core RAG functionality including document retrieval, context ranking,
semantic coherence validation, and answer generation with conversation support.

Written by DJ Leamen (2025-2026)
"""

import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from loguru import logger
from openai import AuthenticationError, APITimeoutError, OpenAIError, RateLimitError

from src.config import settings
from src.vector_store import DocumentIndex
from src.document_processor import DocumentProcessor
from src.semantic_coherence import SemanticCoherenceValidator, CoherenceMetrics, FallbackAction


ANSWER_GENERATION_MESSAGES = {
    "openai_quota_exceeded": (
        "OpenAI API credits or quota are exhausted. Check billing and usage "
        "limits for the project associated with OPENAI_API_KEY, then retry. "
        "Your documents do not need to be uploaded again."
    ),
    "openai_authentication_failed": "OpenAI rejected the API key. Check OPENAI_API_KEY and restart the app.",
    "openai_timeout": "OpenAI answer generation timed out. Please retry.",
    "openai_rate_limited": "OpenAI's request rate limit was reached. Wait briefly, then retry.",
    "openai_generation_failed": (
        "OpenAI answer generation failed. Check the server logs and model configuration, then retry."
    ),
}


class AnswerGenerationError(RuntimeError):
    """Expose a safe, actionable generation failure to callers."""

    def __init__(self, message: str, code: str) -> None:
        """Store the public message and machine-readable failure code."""
        super().__init__(message)
        self.code = code


@dataclass
class QueryResult:
    '''
    Result of a Q&A query.
    
    Contains the generated answer, source documents, confidence scores,
    and optional coherence validation metrics.
    '''
    query: str
    answer: str
    source_documents: List[Document]
    confidence_scores: List[float]
    metadata: Dict[str, Any]
    coherence_metrics: Optional[CoherenceMetrics] = None
    fallback_action: Optional[FallbackAction] = None


class RAGEngine:
    '''
    Main RAG engine for document Q&A.
    
    Handles document ingestion, retrieval, context ranking, and answer
    generation with optional semantic coherence validation.
    '''

    def __init__(
        self,
        index_name: str = "default",
        enable_coherence_validation: Optional[bool] = None,
        document_index: Optional[DocumentIndex] = None,
    ):
        '''
        Initialize RAG engine.
        
        :param index_name: Name of the document index to use
        :param enable_coherence_validation: Enable semantic coherence validation
            (None uses the ENABLE_COHERENCE_VALIDATION setting)
        :param document_index: Optional already-loaded index to share. Engines
            built for the same index (e.g. one conversational engine per web
            session) pass the shared index so they see documents added through
            any engine, and so the vector store and embedding model are loaded
            once per index instead of once per engine.
        '''
        self.index_name = index_name
        if document_index is not None and document_index.index_name != index_name:
            raise ValueError(
                f"document_index is for {document_index.index_name!r}, not {index_name!r}"
            )
        self.document_index = document_index or DocumentIndex(index_name)
        self.document_processor = DocumentProcessor()

        # Initialize semantic coherence validator
        if enable_coherence_validation is None:
            enable_coherence_validation = settings.enable_coherence_validation
        self.enable_coherence_validation = enable_coherence_validation
        if enable_coherence_validation:
            # Reuse the vector store's embedding backend so coherence validation
            # doesn't load a second copy of the local model per cached engine.
            self.coherence_validator = SemanticCoherenceValidator(
                embeddings=self.document_index.vector_store.embeddings
            )
            logger.info("Semantic coherence validation enabled")
        else:
            self.coherence_validator = None
            logger.info("Semantic coherence validation disabled")

        # Initialize LLM
        self.llm = ChatOpenAI(
            model=settings.chat_model,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            timeout=settings.request_timeout
        )

        # Create prompt template
        self.prompt_template = self._create_prompt_template()

        logger.info(f"RAG Engine initialized with index: {index_name}")

    def _create_prompt_template(self) -> PromptTemplate:
        '''
        Create the prompt template for Q&A.
        
        :return: Configured PromptTemplate for answer generation
        '''
        template = '''You are a helpful AI assistant that answers questions based on the provided context chunks from documents.
Use only the information from the context to answer questions. If the context doesn't contain enough information
to answer the question, say so clearly.

Note: The context below consists of relevant text chunks (segments) extracted from larger documents.
If a chunk contains the queried term, a direct definition, or an exact phrase match, prioritize that evidence.
Do not say a term is missing when it appears with line breaks, repeated headings, or light formatting noise.

Context chunks:
{context}

Question: {question}

Instructions:
1. Answer based only on the provided context chunks
2. Be specific and cite relevant parts of the context
3. If the context is insufficient, state this clearly
4. Provide a comprehensive answer when possible
5. If there are multiple relevant chunks, synthesize them
6. Prefer direct definitions when the context contains one
7. Respond in paragraph format, avoid using markdown
8. For summaries of multiple documents, cover the distinct topics in each provided source,
   not just the course syllabus. State when the retrieved excerpts provide only partial coverage.

Answer:'''

        return PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )

    def add_documents(self, file_paths: List[str], metadata: Optional[Dict[str, Any]] = None) -> int:
        '''
        Add documents to the RAG system.
        
        :param file_paths: List of document file paths to add
        :param metadata: Optional metadata to attach to all documents
        :return: Number of document chunks added
        '''
        all_documents = []

        for file_path in file_paths:
            try:
                logger.info(f"Processing document: {file_path}")
                documents = self.document_processor.process_document(
                    file_path, metadata)
                all_documents.extend(documents)
                logger.info(f"Added {len(documents)} chunks from {file_path}")
            except Exception as e:
                logger.error(f"Error processing {file_path}: {e}")
                continue

        if all_documents:
            self.document_index.add_documents(all_documents)
            logger.info(
                f"Successfully added {len(all_documents)} total document chunks")
            return len(all_documents)
        else:
            logger.warning("No documents were successfully processed")
            return 0

    def _is_overview_question(self, question: str) -> bool:
        """Identify explicit corpus-wide summaries without changing topic lookups."""
        current_question = question.rsplit("Current question:", 1)[-1]
        normalized = self._normalize_text(current_question)
        collection = (
            r'(?:(?:all|the|my|these|our|your|uploaded|provided|available)\s+)*'
            r'(?:documents|files|notes|uploads|corpus)'
        )
        return bool(re.fullmatch(
            rf'(?:please )?(?:'
            rf'(?:summarize|summarise) {collection}|'
            rf'(?:(?:give|provide|show)(?: me)? )?(?:a |an )?(?:summary|overview) of {collection}|'
            rf'what are the (?:main|key|major) topics(?: covered)?(?: in| across| by) {collection}'
            rf')(?: please)?',
            normalized,
        ))

    def _retrieve_documents(self, question: str, k: int, include_scores: bool):
        '''
        Retrieve documents with optional similarity scores.
        
        :param question: Query question text
        :param k: Number of documents to retrieve
        :param include_scores: Whether to include similarity scores
        :return: Tuple of (source_documents, confidence_scores)
        '''
        if self.document_index.vector_store.document_count == 0:
            return [], []

        initial_k = min(k * 3, 20)
        overview = self._is_overview_question(question)
        if overview:
            initial_k = max(self.document_index.vector_store.document_count, 1)

        if hasattr(self.document_index.vector_store, 'similarity_search_with_score'):
            doc_score_pairs = self.document_index.search_with_scores(
                question, initial_k)
            filtered_pairs = self._rerank_and_filter_chunks(
                question, doc_score_pairs, target_k=k)
            source_documents = [doc for doc, score in filtered_pairs]
            confidence_scores = [float(score) for doc, score in filtered_pairs] if include_scores else []
        else:
            source_documents = self.document_index.search(question, initial_k)
            source_documents = self._filter_chunks_by_relevance(
                question, source_documents, target_k=k)
            confidence_scores = []

        return source_documents, confidence_scores

    def _generate_answer(self, context: str, question: str) -> str:
        '''
        Generate answer from context and question.
        
        :param context: Retrieved document context
        :param question: User's question
        :return: Generated answer text
        '''
        prompt = self.prompt_template.format(
            context=context, question=question)
        try:
            response = self.llm.invoke(prompt)
            answer = getattr(response, "content", response)
            if not isinstance(answer, str):
                answer = str(answer)
            logger.info("Successfully generated answer")
            return answer.strip()
        except OpenAIError as error:
            raise self._openai_failure(error) from error

    @staticmethod
    def _openai_failure(error: OpenAIError) -> AnswerGenerationError:
        '''
        Convert an OpenAI error into one that is safe to show to users.
        
        :param error: Error raised by the OpenAI client
        :return: Error with a public message and code
        '''
        code = getattr(error, "code", None)
        body = getattr(error, "body", None)
        error_type = body.get("type") if isinstance(body, dict) else None
        logger.error(
            "OpenAI request failed: type={}, status={}, code={}",
            type(error).__name__, getattr(error, "status_code", None), code,
        )
        if code in {"insufficient_quota", "credit_balance_exhausted"} or error_type == "insufficient_quota":
            public_code = "openai_quota_exceeded"
        elif isinstance(error, AuthenticationError):
            public_code = "openai_authentication_failed"
        elif isinstance(error, APITimeoutError):
            public_code = "openai_timeout"
        elif isinstance(error, RateLimitError):
            public_code = "openai_rate_limited"
        else:
            public_code = "openai_generation_failed"
        return AnswerGenerationError(ANSWER_GENERATION_MESSAGES[public_code], public_code)

    def _apply_coherence_boost(self, question: str, fallback_action, original_k: int,
                               include_scores: bool):
        '''
        Apply k-boost fallback and regenerate answer.
        
        :param question: Query question text
        :param fallback_action: FallbackAction object with boost configuration
        :param original_k: Original k value before boost
        :param include_scores: Whether to include similarity scores
        :return: Tuple of (boosted_documents, boosted_scores, None)
        '''
        if not fallback_action.boost_k or not fallback_action.new_k_value:
            return None, None, None

        if fallback_action.new_k_value <= original_k:
            return None, None, None

        logger.info(
            f"Boosting k from {original_k} to {fallback_action.new_k_value}")

        try:
            boosted_source_documents, boosted_confidence_scores = self._retrieve_documents(
                question, fallback_action.new_k_value, include_scores,
            )
        except (OpenAIError, RuntimeError, ValueError, OSError):
            logger.exception("Coherence retrieval boost unavailable; keeping the original answer")
            return None, None, None

        return boosted_source_documents, boosted_confidence_scores, None

    def _apply_coherence_fallbacks(self, question: str, answer: str, source_documents,
                                   confidence_scores, coherence_metrics, fallback_action,
                                   original_k: int, include_scores: bool,
                                   retrieval_query: Optional[str] = None):
        '''
        Apply coherence fallback actions.
        
        :param question: Question text used to generate the answer
        :param retrieval_query: Text to search and score with (defaults to question)
        :param answer: Generated answer
        :param source_documents: Retrieved source documents
        :param confidence_scores: Similarity scores
        :param coherence_metrics: CoherenceMetrics object
        :param fallback_action: FallbackAction object
        :param original_k: Original k value
        :param include_scores: Whether scores are available
        :return: Final answer, sources, scores, and the final diagnostic and action
        '''
        if not coherence_metrics.needs_fallback:
            return answer, source_documents, confidence_scores, coherence_metrics, fallback_action

        retrieval_query = retrieval_query or question

        logger.info(
            f"Applying coherence fallbacks. Level: {coherence_metrics.coherence_level.value}")

        # 1. Boost k if needed
        boosted_docs, boosted_scores, _ = self._apply_coherence_boost(
            retrieval_query, fallback_action, original_k, include_scores)

        if boosted_docs and len(boosted_docs) > len(source_documents):
            boosted_context = self._prepare_context(boosted_docs, retrieval_query)
            answer = self._generate_answer(boosted_context, question)
            source_documents = boosted_docs
            confidence_scores = boosted_scores
            logger.info("Regenerated answer with boosted retrieval; rescoring semantic support")
            try:
                coherence_metrics, fallback_action = self.coherence_validator.validate_coherence(
                    query=retrieval_query, retrieved_chunks=source_documents, generated_answer=answer,
                )
            except (RuntimeError, ValueError, OSError):
                logger.exception("Semantic support unavailable after regeneration")
                return answer, source_documents, confidence_scores, None, None

        return answer, source_documents, confidence_scores, coherence_metrics, fallback_action

    def _validate_and_apply_coherence(self, question: str, source_documents, answer: str,
                                      confidence_scores, original_k: int, include_scores: bool,
                                      enable_coherence_fallback: bool,
                                      retrieval_query: Optional[str] = None):
        '''
        Validate coherence and apply fallbacks if needed.
        
        :param question: Question text used to generate the answer
        :param retrieval_query: Text to search and score with (defaults to question)
        :param source_documents: Retrieved source documents
        :param answer: Generated answer
        :param confidence_scores: Similarity scores
        :param original_k: Original k value
        :param include_scores: Whether scores are available
        :param enable_coherence_fallback: Whether to apply fallbacks
        :return: Tuple of (final_answer, source_documents, confidence_scores, coherence_metrics, fallback_action)
        '''
        if not (self.enable_coherence_validation and self.coherence_validator and enable_coherence_fallback):
            return answer, source_documents, confidence_scores, None, None

        try:
            coherence_metrics, fallback_action = self.coherence_validator.validate_coherence(
                query=retrieval_query or question,
                retrieved_chunks=source_documents,
                generated_answer=answer
            )

        except (RuntimeError, ValueError, OSError):
            logger.exception("Semantic support validation unavailable")
            return answer, source_documents, confidence_scores, None, None

        return self._apply_coherence_fallbacks(
            question, answer, source_documents, confidence_scores,
            coherence_metrics, fallback_action, original_k, include_scores,
            retrieval_query=retrieval_query,
        )

    def query(
        self,
        question: str,
        k: Optional[int] = None,
        include_sources: bool = True,
        include_scores: bool = True,
        enable_coherence_fallback: bool = True,
        retrieval_query: Optional[str] = None,
    ) -> QueryResult:
        '''
        Query the RAG system with a question.
        
        :param question: Question text given to the model (may include conversation context)
        :param k: Number of documents to retrieve (None uses default)
        :param include_sources: Include source documents in result
        :param include_scores: Include similarity scores in result
        :param enable_coherence_fallback: Enable coherence validation fallbacks
        :param retrieval_query: Text to search, rank and score with, when it should
            differ from ``question`` (conversational mode keeps earlier turns out
            of retrieval). Defaults to ``question``.
        :return: QueryResult with answer, sources, and metadata
        '''
        logger.info(f"Processing query: {question}")
        search_query = retrieval_query or question

        k = k or settings.top_k_results
        original_k = k

        # Retrieve documents
        try:
            source_documents, confidence_scores = self._retrieve_documents(
                search_query, k, include_scores)
        except OpenAIError as error:
            # OpenAI embeddings are the first call to fail when credits run out.
            raise self._openai_failure(error) from error

        if not source_documents:
            logger.warning("No relevant chunks found for query")
            return QueryResult(
                query=question,
                answer="I couldn't find any relevant information in the document chunks to answer your question.",
                source_documents=[],
                confidence_scores=[],
                metadata={"retrieval_count": 0}
            )

        # Generate answer
        context = self._prepare_context(source_documents, search_query)
        answer = self._generate_answer(context, question)

        # Validate coherence and apply fallbacks
        final_answer, source_documents, confidence_scores, coherence_metrics, fallback_action = \
            self._validate_and_apply_coherence(
                question, source_documents, answer, confidence_scores,
                original_k, include_scores, enable_coherence_fallback,
                retrieval_query=search_query,
            )

        # Prepare metadata
        final_context = self._prepare_context(source_documents, search_query)
        phrase_candidates = self._extract_phrase_candidates(search_query)

        metadata = {
            "retrieval_count": len(source_documents),
            "context_length": len(final_context),
            "prompt_length": len(self.prompt_template.format(context=final_context, question=question)),
            "model_used": settings.chat_model,
            "original_k": original_k,
            "final_k": len(source_documents),
            "coherence_validation_enabled": self.enable_coherence_validation,
            "coherence_validation_status": (
                "complete" if coherence_metrics else
                "unavailable" if self.enable_coherence_validation and enable_coherence_fallback else
                "disabled"
            ),
            "retrieved_source_count": len({
                doc.metadata.get("source") or doc.metadata.get("filename", "unknown")
                for doc in source_documents
            }),
            "retrieval_strategy": "corpus_overview" if self._is_overview_question(search_query) else "focused",
            "score_kind": "retrieval_relevance",
            "exact_match_chunks": sum(
                1 for doc in source_documents
                if self._get_phrase_match_score(
                    self._normalize_text(doc.page_content), phrase_candidates
                ) > 0
            ),
        }

        if coherence_metrics:
            metadata.update({
                "coherence_level": coherence_metrics.coherence_level.value,
                "coherence_delta": coherence_metrics.coherence_delta,
                "query_chunk_cosine": coherence_metrics.query_chunk_cosine,
                "chunk_generation_cosine": coherence_metrics.chunk_generation_cosine,
                "query_generation_cosine": coherence_metrics.query_generation_cosine
            })
            metadata["answer_support_cosine"] = coherence_metrics.answer_support_cosine
            metadata["semantic_support_note"] = (
                "Embedding similarity is a diagnostic, not a probability of factual correctness."
            )
            if fallback_action and fallback_action.flag_uncertainty:
                metadata["semantic_support_warning"] = fallback_action.uncertainty_message

        return QueryResult(
            query=question,
            answer=final_answer,
            source_documents=source_documents if include_sources else [],
            confidence_scores=confidence_scores if include_scores and confidence_scores is not None else [],
            metadata=metadata,
            coherence_metrics=coherence_metrics,
            fallback_action=fallback_action
        )

    def _normalize_text(self, text: str) -> str:
        '''
        Normalize text for keyword and phrase matching.

        :param text: Source text
        :return: Lowercased text with punctuation collapsed to spaces
        '''
        normalized = re.sub(r'[^a-z0-9]+', ' ', text.lower())
        return re.sub(r'\s+', ' ', normalized).strip()

    def _extract_question_keywords(self, question: str) -> set:
        '''
        Extract meaningful keywords from question by removing stop words.
        
        :param question: Question text
        :return: Set of non-stop-word keywords
        '''
        question_words = set(self._normalize_text(question).split())
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at',
                      'to', 'for', 'of', 'with', 'is', 'are', 'was', 'were',
                      'what', 'when', 'where', 'who', 'why', 'how', 'which',
                      'does', 'do', 'did', 'can', 'could', 'should', 'would',
                      'explain', 'define', 'describe', 'tell', 'about'}
        return question_words - stop_words

    def _extract_phrase_candidates(self, question: str) -> List[str]:
        '''
        Build phrase candidates that should receive exact-match boosts.

        :param question: Query text
        :return: Ordered list of normalized phrase candidates
        '''
        normalized_question = self._normalize_text(question)
        if not normalized_question:
            return []

        candidates = []
        trimmed_question = normalized_question
        leading_patterns = (
            'what is ', 'what are ', 'who is ', 'who are ', 'where is ',
            'where are ', 'define ', 'explain ', 'describe ',
            'tell me about ', 'give me ', 'show me ',
        )

        for pattern in leading_patterns:
            if trimmed_question.startswith(pattern):
                trimmed_question = trimmed_question[len(pattern):].strip()
                break

        if len(trimmed_question.split()) >= 2:
            candidates.append(trimmed_question)

        keyword_phrase = ' '.join(
            word for word in normalized_question.split()
            if word in self._extract_question_keywords(question)
        ).strip()
        if len(keyword_phrase.split()) >= 2 and keyword_phrase not in candidates:
            candidates.append(keyword_phrase)

        if normalized_question not in candidates:
            candidates.append(normalized_question)

        return candidates

    def _normalize_vector_score(self, raw_score: float) -> float:
        '''
        Convert raw vector-store score to a relevance-oriented score.

        FAISS returns distance-like scores where smaller is better.

        :param raw_score: Raw score from vector search
        :return: Relevance score where larger is better
        '''
        distance = max(float(raw_score), 0.0)
        return 1.0 / (1.0 + distance)

    def _get_phrase_match_score(self, content_normalized: str, phrase_candidates: List[str]) -> float:
        '''
        Score exact phrase matches after normalization.

        :param content_normalized: Normalized chunk content
        :param phrase_candidates: Query-derived phrase candidates
        :return: Phrase match score between 0 and 1
        '''
        for phrase in phrase_candidates:
            if phrase and phrase in content_normalized:
                if content_normalized.startswith(phrase):
                    return 1.0
                return 0.9
        return 0.0

    def _describe_match_signals(self, content: str, question: str) -> str:
        '''
        Describe lexical match signals to help the answer-generation prompt.

        :param content: Chunk content
        :param question: Query text
        :return: Short signal summary
        '''
        content_normalized = self._normalize_text(content)
        question_keywords = self._extract_question_keywords(question)
        phrase_candidates = self._extract_phrase_candidates(question)
        keyword_matches = sorted(question_keywords & set(content_normalized.split()))
        exact_phrase_match = self._get_phrase_match_score(
            content_normalized, phrase_candidates
        ) > 0

        signals = []
        if exact_phrase_match:
            signals.append("exact phrase match")
        if keyword_matches:
            signals.append(
                f"keyword overlap {len(keyword_matches)}/{max(len(question_keywords), 1)}"
            )

        return ", ".join(signals) if signals else "semantic match only"

    def _calculate_chunk_score(self, doc: Document, similarity_score: float,
                               question_keywords: set, phrase_candidates: List[str]) -> tuple:
        '''
        Calculate combined relevance score for a document chunk.
        
        :param doc: Document chunk
        :param similarity_score: Vector similarity score
        :param question_keywords: Set of question keywords
        :return: Tuple of (doc, combined_score, source)
        '''
        content_normalized = self._normalize_text(doc.page_content)
        vector_score = self._normalize_vector_score(similarity_score)

        # Keyword overlap bonus
        content_words = set(content_normalized.split())
        keyword_matches = len(question_keywords & content_words)
        keyword_score = min(
            keyword_matches / max(len(question_keywords), 1), 1.0)

        # Exact phrase matches should dominate straightforward definition lookups.
        phrase_match_score = self._get_phrase_match_score(
            content_normalized, phrase_candidates
        )

        # Bonus when every keyword appears in the chunk, even if formatting is noisy.
        all_keywords_present = bool(question_keywords) and question_keywords.issubset(content_words)
        coverage_bonus = 1.0 if all_keywords_present else 0.0

        # Content length penalty
        length_penalty = self._get_length_penalty(len(doc.page_content))

        # Combined score
        combined_score = (
            vector_score * 0.25 +
            keyword_score * 0.2 +
            phrase_match_score * 0.45 +
            coverage_bonus * 0.05 +
            length_penalty * 0.05
        )

        return (doc, combined_score,
                doc.metadata.get('source') or doc.metadata.get('filename', 'unknown'))

    def _get_length_penalty(self, content_length: int) -> float:
        '''
        Calculate penalty based on content length.
        
        :param content_length: Length of content in characters
        :return: Penalty multiplier (0.8-1.0)
        '''
        if content_length < 100:
            return 0.8  # Short chunks are less likely to be comprehensive
        elif content_length > 2000:
            return 0.9  # Very long chunks might be too general
        else:
            return 1.0

    def _select_diverse_chunks(self, scored_chunks: List[tuple], target_k: int,
                               balance_sources: bool = False) -> List[tuple]:
        '''
        Select chunks with source diversity preference.
        
        :param scored_chunks: List of (doc, score, source) tuples
        :param target_k: Target number of chunks to select
        :param balance_sources: Select one chunk per source per round for overviews
        :return: List of (doc, score) tuples with diverse sources
        '''
        selected_chunks = []
        source_counts = {}
        if balance_sources:
            remaining = list(scored_chunks)
            while remaining and len(selected_chunks) < target_k:
                next_round = []
                seen_sources = set()
                for doc, score, source in remaining:
                    if source in seen_sources or len(selected_chunks) >= target_k:
                        next_round.append((doc, score, source))
                    else:
                        selected_chunks.append((doc, score))
                        seen_sources.add(source)
                remaining = next_round
            return selected_chunks

        # First pass: Select top chunks with source diversity
        for doc, score, source in scored_chunks:
            if len(selected_chunks) >= target_k:
                break

            # Prefer variety, but allow up to 3 chunks from same source
            if source_counts.get(source, 0) < 3 or len(selected_chunks) < target_k // 2:
                selected_chunks.append((doc, score))
                source_counts[source] = source_counts.get(source, 0) + 1

        # Second pass: Fill remaining slots if needed
        if len(selected_chunks) < target_k:
            selected_chunks = self._fill_remaining_slots(
                scored_chunks, selected_chunks, target_k
            )

        return selected_chunks

    def _fill_remaining_slots(self, scored_chunks: List[tuple],
                              selected_chunks: List[tuple], target_k: int) -> List[tuple]:
        '''
        Fill remaining slots with high-scoring chunks avoiding duplicates.
        
        :param scored_chunks: List of all scored chunks
        :param selected_chunks: Currently selected chunks
        :param target_k: Target number of chunks
        :return: Updated list of selected chunks
        '''
        for doc, score, _ in scored_chunks:
            if len(selected_chunks) >= target_k:
                break
            if not any(d.page_content == doc.page_content for d, _ in selected_chunks):
                selected_chunks.append((doc, score))
        return selected_chunks

    def _rerank_and_filter_chunks(
        self,
        question: str,
        doc_score_pairs: List[tuple],
        target_k: int
    ) -> List[tuple]:
        '''
        Rerank and filter chunks using multiple criteria.
        
        :param question: Query question text
        :param doc_score_pairs: List of (document, similarity_score) tuples
        :param target_k: Target number of chunks to return
        :return: List of top-k (document, score) tuples after reranking
        '''
        if not doc_score_pairs:
            return []

        # Extract keywords for relevance scoring
        question_keywords = self._extract_question_keywords(question)
        phrase_candidates = self._extract_phrase_candidates(question)

        # Calculate enhanced scores for each chunk
        scored_chunks = [
            self._calculate_chunk_score(
                doc, similarity_score, question_keywords, phrase_candidates)
            for doc, similarity_score in doc_score_pairs
        ]
        if self._is_overview_question(question):
            overview_chunks = []
            for doc, score, source in scored_chunks:
                chunk_id = doc.metadata.get("chunk_id")
                if isinstance(chunk_id, int) and chunk_id >= 0:
                    score += 0.15 / (1 + chunk_id)
                if re.search(r'\b(at a glance|overview|contents|main topics)\b',
                             self._normalize_text(doc.page_content)):
                    score += 0.15
                overview_chunks.append((doc, score, source))
            scored_chunks = overview_chunks

        # Sort by combined score
        scored_chunks.sort(key=lambda x: x[1], reverse=True)

        # Apply diversity selection
        selected_chunks = self._select_diverse_chunks(
            scored_chunks, target_k, balance_sources=self._is_overview_question(question),
        )

        logger.info(
            f"Reranked {len(doc_score_pairs)} chunks to {len(selected_chunks)} using enhanced scoring")

        return selected_chunks[:target_k]

    def _filter_chunks_by_relevance(
        self,
        question: str,
        documents: List[Document],
        target_k: int
    ) -> List[Document]:
        '''
        Filter chunks by relevance when scores aren't available.
        
        :param question: Query question text
        :param documents: List of documents to filter
        :param target_k: Target number of documents to return
        :return: List of top-k most relevant documents
        '''
        if not documents:
            return []

        if self._is_overview_question(question):
            return [
                doc for doc, _ in self._rerank_and_filter_chunks(
                    question, [(doc, 1.0) for doc in documents], target_k,
                )
            ]

        question_words = set(self._normalize_text(question).split())

        # Calculate relevance scores
        scored_docs = []
        for doc in documents:
            content_lower = self._normalize_text(doc.page_content)

            # Count keyword matches
            content_words = set(content_lower.split())
            matches = len(question_words & content_words)

            # Normalize by question length
            relevance_score = matches / max(len(question_words), 1)

            scored_docs.append((doc, relevance_score))

        # Sort by relevance
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        # Return top k
        filtered = [doc for doc, _ in scored_docs[:target_k]]

        logger.info(
            f"Filtered {len(documents)} chunks to {len(filtered)} based on relevance")

        return filtered

    def _prepare_context(self, documents: List[Document], question: Optional[str] = None) -> str:
        '''
        Prepare context string from retrieved documents.
        
        :param documents: List of retrieved documents
        :param question: Optional query text used to annotate lexical match signals
        :return: Formatted context string for prompt
        '''
        context_parts = []

        for i, doc in enumerate(documents, 1):
            # Extract source info
            source = doc.metadata.get('source', 'Unknown')
            chunk_id = doc.metadata.get('chunk_id', i)
            signal_text = ""
            if question:
                signal_text = (
                    f"Match signals: {self._describe_match_signals(doc.page_content, question)}\n"
                )

            # Format document chunk
            context_part = (
                f"Document {i} (Source: {source}, Chunk: {chunk_id}):\n"
                f"{signal_text}{doc.page_content}\n"
            )
            context_parts.append(context_part)

        return "\n".join(context_parts)

    def batch_query(self, questions: List[str], **kwargs) -> List[QueryResult]:
        '''
        Process multiple queries in batch.
        
        :param questions: List of question strings
        :param kwargs: Additional arguments passed to query method
        :return: List of QueryResult objects
        '''
        results = []

        for question in questions:
            try:
                result = self.query(question, **kwargs)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing question '{question}': {e}")
                # Add error result
                error_result = QueryResult(
                    query=question,
                    answer=f"Error processing question: {str(e)}",
                    source_documents=[],
                    confidence_scores=[],
                    metadata={"error": str(e)}
                )
                results.append(error_result)

        return results

    def get_index_stats(self) -> Dict[str, Any]:
        '''
        Get statistics about the document index.

        :return: Dictionary with index statistics including document count
        '''
        return {
            "index_name": self.index_name,
            "vector_store_type": settings.vector_db_type,
            "embedding_model": self.document_index.vector_store.embedding_model,
            "chunk_count": self.document_index.vector_store.document_count,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap
        }

    def clear_index(self) -> None:
        '''
        Clear the document index and delete all documents/chunks.

        Removes all vectors and metadata from the vector store and
        resets the index to empty state.
        '''
        self.document_index.clear_index()
        logger.info(f"Document index '{self.index_name}' cleared completely")


class ConversationalRAG(RAGEngine):
    '''
    Extended RAG engine with conversation memory.
    
    Maintains conversation history for multi-turn dialogues with
    context-aware responses.
    '''

    def __init__(
        self,
        index_name: str = "default",
        enable_coherence_validation: Optional[bool] = None,
        document_index: Optional[DocumentIndex] = None,
    ):
        super().__init__(index_name, enable_coherence_validation, document_index)
        self.conversation_history: List[Dict[str, str]] = []
        self.max_history_length = 10

    def conversational_query(self, question: str, **kwargs) -> QueryResult:
        '''
        Query with conversation context.
        
        :param question: User's question text
        :param kwargs: Additional arguments passed to query method
        :return: QueryResult with conversation-aware answer
        '''
        # The model sees earlier turns so it can resolve follow-ups, but
        # retrieval only searches for what this turn asks about: searching with
        # the whole transcript (earlier questions and answers) pulled in chunks
        # for previous topics and defeated exact-phrase matching.
        if self.conversation_history:
            context_question = self._add_conversation_context(question)
        else:
            context_question = question

        # A follow-up keeps the topic of the turn that started its thread, so
        # a chain of follow-ups ("its eigenvalues?" then "how are they
        # computed?") still searches for the original subject.
        topic = (self.conversation_history[-1]["topic"]
                 if self._is_follow_up(question) else question)

        # Get the answer
        result = self.query(
            context_question,
            retrieval_query=self._retrieval_query(question),
            **kwargs,
        )
        # Report the question the user asked, not the prompt with history.
        result.query = question

        # Update conversation history
        self.conversation_history.append({
            "question": question,
            "answer": result.answer,
            "topic": topic,
        })

        # Trim history if too long
        if len(self.conversation_history) > self.max_history_length:
            self.conversation_history = self.conversation_history[-self.max_history_length:]

        return result

    # Words that usually point back at the previous turn ("what are its
    # eigenvalues?"). Such a question can't be searched on its own.
    _FOLLOW_UP_REFERENCE = re.compile(
        r"\b(?:it|its|this|that|these|those|they|them|their|he|him|his|she|her)\b",
        re.IGNORECASE,
    )

    def _is_follow_up(self, question: str) -> bool:
        '''
        Whether this question refers back to the previous turn.

        Corpus-wide requests ("Summarize these documents") are never
        follow-ups, even though "these" is a back-reference word: they need
        the overview retrieval path, which only sees the question itself.

        :param question: Current question text
        :return: True if the question should be searched with earlier turns
        '''
        return (
            bool(self.conversation_history)
            and not self._is_overview_question(question)
            and bool(self._FOLLOW_UP_REFERENCE.search(question))
        )

    def _retrieval_query(self, question: str) -> str:
        '''
        Text to retrieve documents with for this turn.

        The current question on its own, or for a follow-up: the question
        that started the thread, the previous question, and this one. That
        stays at most three questions however long the chain gets. Earlier
        answers are never included: they are model output, not the user's
        topic.

        :param question: Current question text
        :return: Retrieval query text
        '''
        if not self._is_follow_up(question):
            return question
        previous = self.conversation_history[-1]
        parts = [previous["topic"], previous["question"], question]
        return " ".join(dict.fromkeys(parts))

    def _add_conversation_context(self, question: str) -> str:
        '''
        Add conversation history to the current question.
        
        :param question: Current question text
        :return: Question with conversation context prepended
        '''
        if not self.conversation_history:
            return question

        context_parts = ["Previous conversation context:"]

        # Add last few exchanges
        recent_history = self.conversation_history[-3:]  # Last 3 exchanges
        for i, exchange in enumerate(recent_history, 1):
            context_parts.append(f"Q{i}: {exchange['question']}")
            # Truncate long answers, only appending the ellipsis when the
            # answer was actually cut off (avoids a misleading "..." on short
            # answers being fed to the model as context).
            answer = exchange['answer']
            truncated_answer = f"{answer[:200]}..." if len(answer) > 200 else answer
            context_parts.append(f"A{i}: {truncated_answer}")

        context_parts.append(f"\nCurrent question: {question}")

        return "\n".join(context_parts)

    def clear_conversation(self) -> None:
        '''
        Clear conversation history.
        
        Resets the conversation history to empty state for a fresh session.
        '''
        self.conversation_history = []
        logger.info("Conversation history cleared")
