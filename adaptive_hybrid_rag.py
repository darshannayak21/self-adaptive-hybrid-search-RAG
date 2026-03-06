"""
SELF-ADAPTIVE HYBRID RAG SYSTEM
Combines: Query Complexity Assessment + Hybrid Search (Vector+BM25) + Reranking + Gemini
The system automatically adapts its retrieval strategy based on query complexity
"""

import os
import fitz
from pathlib import Path
from typing import List, Dict, Tuple
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
import meilisearch
import google.generativeai as genai
import json
import re


# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Configuration for Self-Adaptive Hybrid RAG"""
    
    # API Keys
    GEMINI_API_KEY = "AIzaSyBH8SsbIJnGhgkdnfVan_7EmC1BiPIhutg"
    
    # Paths
    BASE_DIR = Path(__file__).parent
    DATA_DIR = BASE_DIR / "data"
    PDF_DIR = DATA_DIR / "pdfs"
    CHROMA_DIR = DATA_DIR / "chroma_db"
    
    # Meilisearch
    MEILISEARCH_HOST = "http://127.0.0.1:7700"
    MEILISEARCH_INDEX = "pdf_documents"
    
    # Models
    EMBEDDING_MODEL = "nomic-ai/nomic-embed-text-v1.5"
    RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    GEMINI_MODEL = "gemini-2.0-flash"
    
    # Chunking
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 150
    
    # Retrieval Parameters by Complexity
    SIMPLE_RETRIEVAL = {"top_k_vector": 5, "top_k_bm25": 5, "top_k_rerank": 3}
    MODERATE_RETRIEVAL = {"top_k_vector": 10, "top_k_bm25": 10, "top_k_rerank": 7}
    COMPLEX_RETRIEVAL = {"top_k_vector": 15, "top_k_bm25": 15, "top_k_rerank": 10}


Config.PDF_DIR.mkdir(parents=True, exist_ok=True)
Config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# QUERY COMPLEXITY ASSESSOR
# ============================================================================

class QueryComplexityAssessor:
    """Assesses query complexity and suggests retrieval strategy"""
    
    def __init__(self, api_key: str, model_name: str):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)
    
    def assess_query(self, query: str) -> Dict:
        """Analyze query and return complexity assessment"""
        print(f"\n🧠 Assessing query complexity...")
        
        prompt = f"""Analyze the following user query and provide a detailed assessment.

Query: "{query}"

Provide your analysis in this EXACT JSON format:
{{
    "complexity_score": <1-5>,
    "query_type": "<factual|analytical|comparative|open-ended>",
    "suggested_strategy": "<standard|expansion|multi-hop>",
    "reasoning": "<brief explanation>"
}}

Complexity Scale:
1 - Simple factual question (e.g., "What is X?")
2 - Direct question requiring basic understanding
3 - Moderate question requiring some context or comparison
4 - Complex question requiring multiple perspectives or analysis
5 - Highly complex question requiring deep reasoning, synthesis, or multi-step logic

Rules:
- Use "standard" for complexity 1-2
- Use "expansion" for complexity 3
- Use "multi-hop" for complexity 4-5

Respond ONLY with the JSON, no additional text."""

        try:
            response = self.model.generate_content(prompt)
            response_text = response.text.strip()
            
            # Extract JSON from response
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                assessment = json.loads(json_match.group())
            else:
                # Fallback if JSON parsing fails
                assessment = {
                    "complexity_score": 3,
                    "query_type": "analytical",
                    "suggested_strategy": "expansion",
                    "reasoning": "Could not parse LLM response, using moderate complexity"
                }
            
            print(f"✓ Complexity Score: {assessment['complexity_score']}/5")
            print(f"✓ Query Type: {assessment['query_type']}")
            print(f"✓ Strategy: {assessment['suggested_strategy'].upper()}")
            print(f"✓ Reasoning: {assessment['reasoning']}")
            
            return assessment
            
        except Exception as e:
            print(f"⚠️  Assessment error: {e}, defaulting to moderate complexity")
            return {
                "complexity_score": 3,
                "query_type": "analytical",
                "suggested_strategy": "expansion",
                "reasoning": "Error in assessment, using safe default"
            }


# ============================================================================
# PDF INGESTION (Same as before)
# ============================================================================

class PDFIngestor:
    def __init__(self, embedding_model, chroma_collection, meili_index):
        self.embedding_model = embedding_model
        self.chroma_collection = chroma_collection
        self.meili_index = meili_index
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
        )
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        print(f"📄 Extracting: {pdf_path}")
        doc = fitz.open(pdf_path)
        text = ""
        num_pages = len(doc)
        for page in doc:
            text += page.get_text()
        doc.close()
        print(f"✓ Extracted {len(text):,} chars from {num_pages} pages")
        return text
    
    def chunk_text(self, text: str, source: str) -> List[Document]:
        documents = [Document(page_content=text, metadata={"source": source})]
        chunks = self.text_splitter.split_documents(documents)
        print(f"✓ Created {len(chunks)} chunks")
        return chunks
    
    def index_chunks(self, chunks: List[Document], pdf_name: str):
        print(f"\n📊 Indexing {len(chunks)} chunks...")
        texts = [chunk.page_content for chunk in chunks]
        metadatas = [{"source": chunk.metadata.get("source", pdf_name), 
                     "chunk_id": i, "pdf_name": pdf_name}
                    for i, chunk in enumerate(chunks)]
        
        print("🧠 Generating embeddings...")
        embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
        
        print("💾 ChromaDB...")
        ids = [f"{pdf_name}_chunk_{i}" for i in range(len(chunks))]
        self.chroma_collection.add(
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        print("🔍 Meilisearch...")
        meili_docs = [{"id": ids[i], "text": text, **meta}
                     for i, (text, meta) in enumerate(zip(texts, metadatas))]
        self.meili_index.add_documents(meili_docs)
        print(f"✅ Indexed!\n")
    
    def ingest_pdf(self, pdf_path: str):
        pdf_name = Path(pdf_path).stem
        print(f"\n{'='*70}\n🚀 Processing: {pdf_name}\n{'='*70}")
        text = self.extract_text_from_pdf(pdf_path)
        chunks = self.chunk_text(text, pdf_path)
        self.index_chunks(chunks, pdf_name)
    
    def ingest_directory(self):
        pdf_files = list(Config.PDF_DIR.glob("*.pdf"))
        if not pdf_files:
            print(f"❌ No PDFs in {Config.PDF_DIR}")
            return
        print(f"\n📚 Found {len(pdf_files)} PDF(s)\n")
        for pdf_file in pdf_files:
            try:
                self.ingest_pdf(str(pdf_file))
            except Exception as e:
                print(f"❌ Error: {e}")


# ============================================================================
# ADAPTIVE HYBRID RETRIEVER
# ============================================================================

class AdaptiveHybridRetriever:
    """Performs adaptive hybrid retrieval based on complexity"""
    
    def __init__(self, embedding_model, chroma_collection, meili_index, llm_model):
        self.embedding_model = embedding_model
        self.chroma_collection = chroma_collection
        self.meili_index = meili_index
        self.llm = llm_model
    
    def vector_search(self, query: str, top_k: int) -> List[Dict]:
        print(f"🔍 Vector search (top {top_k})...")
        query_embedding = self.embedding_model.encode([query])[0]
        results = self.chroma_collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )
        
        documents = []
        if results['ids'][0]:
            for i in range(len(results['ids'][0])):
                documents.append({
                    'id': results['ids'][0][i],
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'score': results['distances'][0][i],
                    'source': 'vector'
                })
        print(f"✓ Found {len(documents)} results")
        return documents
    
    def bm25_search(self, query: str, top_k: int) -> List[Dict]:
        print(f"🔎 BM25 search (top {top_k})...")
        results = self.meili_index.search(query, {'limit': top_k})
        
        documents = []
        for hit in results['hits']:
            documents.append({
                'id': hit['id'],
                'text': hit['text'],
                'metadata': {
                    'source': hit.get('source', ''),
                    'chunk_id': hit.get('chunk_id', 0),
                    'pdf_name': hit.get('pdf_name', '')
                },
                'score': hit.get('_rankingScore', 0),
                'source': 'bm25'
            })
        print(f"✓ Found {len(documents)} results")
        return documents
    
    def merge_deduplicate(self, vector_results: List[Dict], bm25_results: List[Dict]) -> List[Dict]:
        combined = {}
        for doc in vector_results:
            combined[doc['id']] = doc
        for doc in bm25_results:
            if doc['id'] in combined:
                combined[doc['id']]['source'] = 'hybrid'
                combined[doc['id']]['bm25_score'] = doc['score']
            else:
                combined[doc['id']] = doc
        return list(combined.values())
    
    def expand_query(self, original_query: str) -> List[str]:
        """Generate expanded queries for moderate complexity"""
        print(f"\n🔄 Expanding query...")
        
        prompt = f"""Generate 2-3 related search queries to expand the scope of this question:

Original Query: "{original_query}"

Provide ONLY the expanded queries, one per line, without numbering or explanation.
Each query should explore a different angle or aspect of the original question."""

        try:
            response = self.llm.generate_content(prompt)
            expanded_queries = [q.strip() for q in response.text.strip().split('\n') if q.strip()]
            expanded_queries = [original_query] + expanded_queries[:2]  # Original + 2 expansions
            print(f"✓ Generated {len(expanded_queries)} queries:")
            for i, q in enumerate(expanded_queries, 1):
                print(f"   {i}. {q}")
            return expanded_queries
        except:
            return [original_query]
    
    def generate_intermediate_questions(self, complex_query: str) -> List[str]:
        """Generate intermediate questions for multi-hop reasoning"""
        print(f"\n🧩 Generating intermediate questions for multi-hop...")
        
        prompt = f"""For this complex query, break it down into 2-3 foundational questions that need to be answered first:

Complex Query: "{complex_query}"

Provide ONLY the intermediate questions, one per line, without numbering.
These should be simpler sub-questions that help build understanding for the main query."""

        try:
            response = self.llm.generate_content(prompt)
            questions = [q.strip() for q in response.text.strip().split('\n') if q.strip()]
            questions = questions[:3]  # Max 3 intermediate questions
            print(f"✓ Generated {len(questions)} intermediate questions:")
            for i, q in enumerate(questions, 1):
                print(f"   {i}. {q}")
            return questions
        except:
            return [complex_query]
    
    def standard_retrieval(self, query: str, params: Dict) -> List[Dict]:
        """Standard hybrid retrieval"""
        print(f"\n📍 STRATEGY: STANDARD RETRIEVAL")
        vector_results = self.vector_search(query, params['top_k_vector'])
        bm25_results = self.bm25_search(query, params['top_k_bm25'])
        merged = self.merge_deduplicate(vector_results, bm25_results)
        print(f"✓ Merged: {len(merged)} unique documents")
        return merged
    
    def expansion_retrieval(self, query: str, params: Dict) -> List[Dict]:
        """Query expansion retrieval"""
        print(f"\n🔄 STRATEGY: QUERY EXPANSION")
        expanded_queries = self.expand_query(query)
        
        all_results = []
        for eq in expanded_queries:
            print(f"\n  Searching: {eq}")
            vector_results = self.vector_search(eq, params['top_k_vector'] // len(expanded_queries))
            bm25_results = self.bm25_search(eq, params['top_k_bm25'] // len(expanded_queries))
            merged = self.merge_deduplicate(vector_results, bm25_results)
            all_results.extend(merged)
        
        # Deduplicate across all expanded queries
        final_results = {doc['id']: doc for doc in all_results}
        print(f"✓ Total after expansion: {len(final_results)} unique documents")
        return list(final_results.values())
    
    def multihop_retrieval(self, query: str, params: Dict) -> List[Dict]:
        """Multi-hop reasoning retrieval"""
        print(f"\n🧩 STRATEGY: MULTI-HOP REASONING")
        intermediate_questions = self.generate_intermediate_questions(query)
        
        all_context = []
        
        # Retrieve for intermediate questions
        for iq in intermediate_questions:
            print(f"\n  Intermediate: {iq}")
            vector_results = self.vector_search(iq, params['top_k_vector'] // 2)
            bm25_results = self.bm25_search(iq, params['top_k_bm25'] // 2)
            merged = self.merge_deduplicate(vector_results, bm25_results)
            all_context.extend(merged)
        
        # Retrieve for main query
        print(f"\n  Main query: {query}")
        vector_results = self.vector_search(query, params['top_k_vector'])
        bm25_results = self.bm25_search(query, params['top_k_bm25'])
        main_merged = self.merge_deduplicate(vector_results, bm25_results)
        all_context.extend(main_merged)
        
        # Deduplicate
        final_context = {doc['id']: doc for doc in all_context}
        print(f"✓ Total multi-hop context: {len(final_context)} unique documents")
        return list(final_context.values())
    
    def adaptive_retrieve(self, query: str, assessment: Dict) -> List[Dict]:
        """Main adaptive retrieval router"""
        complexity = assessment['complexity_score']
        strategy = assessment['suggested_strategy']
        
        # Select parameters based on complexity
        if complexity <= 2:
            params = Config.SIMPLE_RETRIEVAL
        elif complexity == 3:
            params = Config.MODERATE_RETRIEVAL
        else:
            params = Config.COMPLEX_RETRIEVAL
        
        # Execute strategy
        if strategy == "standard" or complexity <= 2:
            return self.standard_retrieval(query, params)
        elif strategy == "expansion" or complexity == 3:
            return self.expansion_retrieval(query, params)
        else:  # multi-hop or complexity >= 4
            return self.multihop_retrieval(query, params)


# ============================================================================
# RERANKER
# ============================================================================

class Reranker:
    def __init__(self, model_name: str):
        print(f"⚡ Loading reranker: {model_name}")
        self.model = CrossEncoder(model_name, max_length=512)
    
    def rerank(self, query: str, documents: List[Dict], top_k: int) -> List[Dict]:
        if not documents:
            return []
        
        print(f"\n🎯 Reranking {len(documents)} documents (top {top_k})...")
        pairs = [[query, doc['text']] for doc in documents]
        scores = self.model.predict(pairs)
        
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)
        
        reranked = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        top_reranked = reranked[:top_k]
        
        if top_reranked:
            print(f"✓ Top {len(top_reranked)} | Score range: {top_reranked[0]['rerank_score']:.4f} - {top_reranked[-1]['rerank_score']:.4f}")
        return top_reranked


# ============================================================================
# GEMINI LLM
# ============================================================================

class GeminiLLM:
    def __init__(self, api_key: str, model_name: str):
        print(f"🤖 Initializing Gemini: {model_name}")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)
    
    def generate_answer(self, query: str, context_chunks: List[Dict], complexity: int) -> Dict:
        print("\n💬 Generating answer...")
        
        if not context_chunks:
            return {
                'answer': "No relevant information found in the documents.",
                'query': query,
                'num_sources': 0
            }
        
        context = "\n\n".join([
            f"[Source {i+1}] {chunk['metadata'].get('pdf_name', 'Unknown')}\n{chunk['text']}"
            for i, chunk in enumerate(context_chunks)
        ])
        
        detail_instruction = {
            1: "Provide a clear, concise answer (1-2 paragraphs)",
            2: "Provide a detailed answer (2-3 paragraphs)",
            3: "Provide a comprehensive answer (3-4 paragraphs) covering multiple aspects",
            4: "Provide an in-depth, analytical answer (4-5 paragraphs) with multiple perspectives",
            5: "Provide an extensive, multi-layered answer (5+ paragraphs) with deep analysis and synthesis"
        }
        
        instruction = detail_instruction.get(complexity, detail_instruction[3])
        
        prompt = f"""You are an expert AI assistant. Answer based on the provided context.

CONTEXT:
{context}

QUESTION: {query}

INSTRUCTIONS:
{instruction}
- Include specific examples, data, and quotes from sources
- Structure logically with clear explanations
- Reference sources when citing specific information
- Be thorough and accurate

ANSWER:"""

        try:
            response = self.model.generate_content(prompt)
            print(f"✅ Generated ({len(response.text)} chars)")
            return {
                'answer': response.text,
                'query': query,
                'num_sources': len(context_chunks)
            }
        except Exception as e:
            return {'answer': f"Error: {e}", 'query': query, 'num_sources': 0}


# ============================================================================
# MAIN ADAPTIVE HYBRID RAG SYSTEM
# ============================================================================

class AdaptiveHybridRAG:
    """Self-Adaptive Hybrid RAG System"""
    
    def __init__(self):
        print("\n" + "="*70)
        print("🚀 INITIALIZING SELF-ADAPTIVE HYBRID RAG SYSTEM")
        print("="*70 + "\n")
        
        # Embedding model
        print("📥 Loading embedding model...")
        self.embedding_model = SentenceTransformer(Config.EMBEDDING_MODEL, trust_remote_code=True)
        print(f"✓ Loaded\n")
        
        # ChromaDB
        print("💾 ChromaDB...")
        self.chroma_client = chromadb.PersistentClient(path=str(Config.CHROMA_DIR))
        try:
            self.chroma_collection = self.chroma_client.get_collection("pdf_chunks")
            print(f"✓ Connected ({self.chroma_collection.count()} docs)\n")
        except:
            self.chroma_collection = self.chroma_client.create_collection("pdf_chunks", metadata={"hnsw:space": "cosine"})
            print("✓ Created\n")
        
        # Meilisearch
        print("🔍 Meilisearch...")
        self.meili_client = meilisearch.Client(Config.MEILISEARCH_HOST)
        try:
            self.meili_index = self.meili_client.get_index(Config.MEILISEARCH_INDEX)
            print(f"✓ Connected\n")
        except:
            self.meili_client.create_index(Config.MEILISEARCH_INDEX, {'primaryKey': 'id'})
            self.meili_index = self.meili_client.get_index(Config.MEILISEARCH_INDEX)
            print("✓ Created\n")
        
        # Components
        self.llm_model = genai.GenerativeModel(Config.GEMINI_MODEL)
        genai.configure(api_key=Config.GEMINI_API_KEY)
        
        self.assessor = QueryComplexityAssessor(Config.GEMINI_API_KEY, Config.GEMINI_MODEL)
        self.retriever = AdaptiveHybridRetriever(
            self.embedding_model,
            self.chroma_collection,
            self.meili_index,
            self.llm_model
        )
        self.reranker = Reranker(Config.RERANKER_MODEL)
        self.llm = GeminiLLM(Config.GEMINI_API_KEY, Config.GEMINI_MODEL)
        
        print("="*70)
        print("✅ SYSTEM READY!")
        print("="*70 + "\n")
    
    def ingest_pdfs(self):
        ingestor = PDFIngestor(self.embedding_model, self.chroma_collection, self.meili_index)
        ingestor.ingest_directory()
    
    def query(self, question: str) -> Dict:
        print("\n" + "="*70)
        print("🔍 SELF-ADAPTIVE HYBRID RAG QUERY")
        print("="*70)
        print(f"\n❓ Question: {question}")
        
        # Step 1: Assess complexity
        print("\n" + "-"*70)
        print("STEP 1: Query Complexity Assessment")
        print("-"*70)
        assessment = self.assessor.assess_query(question)
        
        # Step 2: Adaptive retrieval
        print("\n" + "-"*70)
        print("STEP 2: Adaptive Hybrid Retrieval")
        print("-"*70)
        retrieved_docs = self.retriever.adaptive_retrieve(question, assessment)
        
        # Step 3: Reranking
        print("\n" + "-"*70)
        print("STEP 3: Reranking")
        print("-"*70)
        rerank_k = Config.COMPLEX_RETRIEVAL['top_k_rerank'] if assessment['complexity_score'] >= 4 else Config.MODERATE_RETRIEVAL['top_k_rerank']
        reranked_docs = self.reranker.rerank(question, retrieved_docs, rerank_k)
        
        # Step 4: Generate answer
        print("\n" + "-"*70)
        print("STEP 4: Answer Generation")
        print("-"*70)
        result = self.llm.generate_answer(question, reranked_docs, assessment['complexity_score'])
        
        return {
            'question': question,
            'answer': result['answer'],
            'assessment': assessment,
            'sources': [
                {
                    'text': doc['text'],
                    'source': doc['metadata'].get('pdf_name', 'Unknown'),
                    'chunk_id': doc['metadata'].get('chunk_id', 0),
                    'rerank_score': doc.get('rerank_score', 0),
                    'search_type': doc.get('source', 'unknown')
                }
                for doc in reranked_docs
            ]
        }
    
    def display_result(self, result: Dict):
        print("\n\n" + "="*70)
        print("📄 FINAL RESULT")
        print("="*70 + "\n")
        
        print(f"❓ Question: {result['question']}\n")
        print(f"🧠 Complexity: {result['assessment']['complexity_score']}/5 ({result['assessment']['query_type']})")
        print(f"📍 Strategy: {result['assessment']['suggested_strategy'].upper()}\n")
        
        print("-"*70)
        print("💡 ANSWER:")
        print("-"*70)
        print(result['answer'])
        
        print("\n" + "-"*70)
        print(f"📚 SOURCES ({len(result['sources'])}):")
        print("-"*70)
        for i, src in enumerate(result['sources'][:5], 1):
            print(f"[{i}] {src['source']} | Chunk {src['chunk_id']} | Score: {src['rerank_score']:.4f}")
        print("\n" + "="*70 + "\n")


# ============================================================================
# MAIN
# ============================================================================

def main():
    import sys
    
    rag = AdaptiveHybridRAG()
    
    if len(sys.argv) > 1 and sys.argv[1] == "ingest":
        print("\n📥 Starting ingestion...\n")
        rag.ingest_pdfs()
        print("\n✅ Complete! Run 'python adaptive_hybrid_rag.py' to query.\n")
        return
    
    print("="*70)
    print("🎯 SELF-ADAPTIVE HYBRID RAG")
    print("="*70)
    print("\n💡 The system adapts its strategy based on your question complexity!")
    print("   • Simple questions → Fast standard search")
    print("   • Moderate questions → Query expansion")
    print("   • Complex questions → Multi-hop reasoning\n")
    print("Type 'quit' to exit\n" + "-"*70 + "\n")
    
    while True:
        question = input("🔍 Question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break
        
        if not question:
            continue
        
        try:
            result = rag.query(question)
            rag.display_result(result)
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    main()
