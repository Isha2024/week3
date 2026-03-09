"""
Blueprint AI Fellowship - Week 3: Retrieval Augmented Generation
================================================================
This file has five parts. We will work through them together during
the session, uncommenting one section at a time.

Make sure you have:
  1. Your API keys in the Replit Secrets tab (GROQ_API_KEY, VOYAGE_API_KEY, PINECONE_API_KEY)
  2. Installed packages: pip install llama-index llama-index-llms-groq llama-index-embeddings-voyageai llama-index-vector-stores-pinecone openai voyageai pinecone
"""

import os
import time

# ============================================================
# PART 1: Connect LlamaIndex to Your Services
# ============================================================
# This configures LlamaIndex to use Groq (LLM), Voyage AI
# (embeddings), and tests the connection with a simple query.
#
# What to observe: You should see a response from the LLM
# confirming everything is wired up.
# ============================================================

from llama_index.core import Settings, VectorStoreIndex, SimpleDirectoryReader
from llama_index.llms.groq import Groq
from llama_index.embeddings.voyageai import VoyageEmbedding

# Configure LlamaIndex to use your services
Settings.llm = Groq(
    model="llama-3.3-70b-versatile",
    api_key=os.environ["GROQ_API_KEY"]
)
Settings.embed_model = VoyageEmbedding(
    model_name="voyage-3.5-lite",
    voyage_api_key=os.environ["VOYAGE_API_KEY"]
)

# Quick test: make sure the LLM connection works
print("=" * 60)
print("PART 1: Testing LLM connection")
print("=" * 60)
test_response = Settings.llm.complete("In one sentence, what is RAG in the context of AI?")
print(f"LLM says: {test_response}\n")

# Quick test: make sure embeddings work
test_embedding = Settings.embed_model.get_text_embedding("Hello world")
print(f"Embedding dimension: {len(test_embedding)} (should be 1024)")
print(f"First 5 values: {test_embedding[:5]}")
print()


# ============================================================
# PART 2: Load and Chunk Documents
# ============================================================
# This reads the sample text files from the /data folder and
# splits them into chunks using LlamaIndex's SentenceSplitter.
#
# What to observe: Try changing chunk_size to 256 and compare
# the chunk count. Watch how overlap preserves info at boundaries.
# ============================================================

# Uncomment the section below when ready:

# from llama_index.core.node_parser import SentenceSplitter
#
# print("=" * 60)
# print("PART 2: Loading and chunking documents")
# print("=" * 60)
#
# # Load all text files from the data folder
# documents = SimpleDirectoryReader("./data").load_data()
# print(f"Loaded {len(documents)} documents")
# for doc in documents:
#     # Show filename and a preview of each document
#     source = doc.metadata.get("file_name", "unknown")
#     preview = doc.text[:100].replace("\n", " ")
#     print(f"  - {source}: \"{preview}...\"")
# print()
#
# # Split into chunks
# splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
# nodes = splitter.get_nodes_from_documents(documents)
# print(f"Split into {len(nodes)} chunks (chunk_size=512, overlap=50)")
# print()
#
# # Show what chunks look like
# print("First 3 chunks:")
# for i, node in enumerate(nodes[:3]):
#     print(f"\n--- Chunk {i} (from {node.metadata.get('file_name', 'unknown')}) ---")
#     print(node.text[:200] + "...")
#     print(f"Length: ~{len(node.text.split())} words")
# print()
#
# # EXPERIMENT: Try a smaller chunk size and see what happens
# splitter_small = SentenceSplitter(chunk_size=256, chunk_overlap=50)
# nodes_small = splitter_small.get_nodes_from_documents(documents)
# print(f"With chunk_size=256: {len(nodes_small)} chunks (vs {len(nodes)} with 512)")
# print()


# ============================================================
# PART 3: Build the Index
# ============================================================
# This embeds all chunks and stores them in Pinecone using
# LlamaIndex's VectorStoreIndex. Compare this to Week 2 where
# you wrote the embed/upsert loop manually.
#
# What to observe: Index creation may take 30-60 seconds the
# first time. The from_documents call does everything automatically.
# ============================================================

# Uncomment the section below when ready:

# from llama_index.vector_stores.pinecone import PineconeVectorStore
# from llama_index.core.node_parser import SentenceSplitter
# from pinecone import Pinecone, ServerlessSpec
#
# print("=" * 60)
# print("PART 3: Building the index in Pinecone")
# print("=" * 60)
#
# # Connect to Pinecone
# pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
#
# # Create a new index for this week (separate from Week 2)
# INDEX_NAME = "week3-rag"
#
# if INDEX_NAME not in pc.list_indexes().names():
#     print(f"Creating index '{INDEX_NAME}'... (this takes 30-60 seconds)")
#     pc.create_index(
#         name=INDEX_NAME,
#         dimension=1024,  # Must match voyage-3.5-lite output
#         metric="cosine",
#         spec=ServerlessSpec(cloud="aws", region="us-east-1")
#     )
#     # Wait for index to be ready
#     while not pc.describe_index(INDEX_NAME).status["ready"]:
#         time.sleep(1)
#     print("Index created!")
# else:
#     print(f"Index '{INDEX_NAME}' already exists, connecting...")
#
# # Wrap Pinecone index for LlamaIndex
# pinecone_index = pc.Index(INDEX_NAME)
# vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
#
# # Load documents and build the index
# # This chunks, embeds, and upserts everything in one call
# documents = SimpleDirectoryReader("./data").load_data()
# splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
#
# index = VectorStoreIndex.from_documents(
#     documents,
#     vector_store=vector_store,
#     transformations=[splitter]
# )
# print(f"Index built! {len(documents)} documents embedded and stored.")
# print()


# ============================================================
# PART 4: Query with RAG
# ============================================================
# This creates a query engine and asks questions. One call does
# the full pipeline: embed question -> search Pinecone -> build
# prompt with context -> send to Groq -> return answer.
#
# What to observe: Try the same queries from Week 2's semantic
# search. Compare raw chunks (Week 2) vs full answers (now).
# ============================================================

# Uncomment the section below when ready:
# (Make sure Part 3 has been run at least once so the index exists)

# from llama_index.vector_stores.pinecone import PineconeVectorStore
# from pinecone import Pinecone
#
# print("=" * 60)
# print("PART 4: Querying with RAG")
# print("=" * 60)
#
# # Connect to existing index
# pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
# pinecone_index = pc.Index("week3-rag")
# vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
#
# # Create index from existing vector store (no re-embedding needed)
# index = VectorStoreIndex.from_vector_store(vector_store)
#
# # Create a query engine
# query_engine = index.as_query_engine(similarity_top_k=3)
#
# # Try some queries
# queries = [
#     "How can I manage stress during finals?",
#     "What are the best ways to study for exams?",
#     "Where can I get food on campus?",
# ]
#
# for q in queries:
#     print(f"\nQ: {q}")
#     response = query_engine.query(q)
#     print(f"A: {response}\n")
#     print("-" * 40)
#
# # Try your own query!
# # my_query = "your question here"
# # response = query_engine.query(my_query)
# # print(f"\nQ: {my_query}")
# # print(f"A: {response}")
# print()


# ============================================================
# PART 5: Custom Prompts
# ============================================================
# This shows how to control the model's behavior by customizing
# the prompt template. The {context_str} placeholder is where
# retrieved chunks go. {query_str} is the user's question.
#
# What to observe: Change the role, add constraints, or ask for
# a specific format. Ask a question the docs can't answer and
# see if the model admits it or hallucinates.
# ============================================================

# Uncomment the section below when ready:
# (Make sure Part 3 has been run at least once so the index exists)

# from llama_index.core import PromptTemplate
# from llama_index.vector_stores.pinecone import PineconeVectorStore
# from pinecone import Pinecone
#
# print("=" * 60)
# print("PART 5: Custom prompts")
# print("=" * 60)
#
# # Connect to existing index
# pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
# pinecone_index = pc.Index("week3-rag")
# vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
# index = VectorStoreIndex.from_vector_store(vector_store)
#
# # Define a custom prompt template
# custom_prompt = PromptTemplate(
#     "You are a friendly campus wellness advisor for Rutgers University students. "
#     "Answer the question using ONLY the context provided below. "
#     "Be specific and practical in your advice. "
#     "If the context does not contain enough information to answer, say: "
#     "'I don't have that information in my current documents.'\n\n"
#     "Context:\n{context_str}\n\n"
#     "Question: {query_str}\n"
#     "Answer: "
# )
#
# # Create query engine with custom prompt
# query_engine = index.as_query_engine(
#     similarity_top_k=3,
#     text_qa_template=custom_prompt
# )
#
# # Test with a question the documents CAN answer
# print("\n--- Question the docs CAN answer ---")
# q1 = "I'm feeling really stressed about my midterms. What should I do?"
# print(f"Q: {q1}")
# response1 = query_engine.query(q1)
# print(f"A: {response1}\n")
#
# # Test with a question the documents CANNOT answer
# print("--- Question the docs CANNOT answer ---")
# q2 = "What is the best programming language for machine learning?"
# print(f"Q: {q2}")
# response2 = query_engine.query(q2)
# print(f"A: {response2}\n")
#
# # ===========================================
# # YOUR TURN: Modify the prompt and experiment
# # ===========================================
# # Try changing the role (e.g., "You are a strict academic advisor")
# # Try adding format constraints (e.g., "Respond in 3 bullet points")
# # Try a stricter grounding instruction
# # Then ask the same questions and compare the answers.
#
# # your_prompt = PromptTemplate(
# #     "YOUR CUSTOM PROMPT HERE\n\n"
# #     "Context:\n{context_str}\n\n"
# #     "Question: {query_str}\n"
# #     "Answer: "
# # )
# #
# # your_engine = index.as_query_engine(
# #     similarity_top_k=3,
# #     text_qa_template=your_prompt
# # )
# #
# # response = your_engine.query("your question here")
# # print(response)
