# Week 3: Retrieval Augmented Generation

Blueprint AI Fellowship | Spring 2026

## Setup

1. Add your API keys in the **Secrets** tab (Tools > Secrets):
   - `GROQ_API_KEY`
   - `VOYAGE_API_KEY`
   - `PINECONE_API_KEY`

2. Install packages in the **Shell** tab:
   ```
   pip install llama-index llama-index-llms-groq llama-index-embeddings-voyageai llama-index-vector-stores-pinecone openai voyageai pinecone
   ```

3. Hit the green **Run** button.

## Structure

- `main.py` - Workshop code (5 parts, uncomment as we go)
- `data/` - Sample documents for the RAG pipeline
- `requirements.txt` - Python dependencies

## Workshop Parts

1. **Connect LlamaIndex** - Configure Groq, Voyage AI, test the connection
2. **Load and Chunk** - Read documents, split into chunks, compare settings
3. **Build the Index** - Embed and store chunks in Pinecone
4. **Query with RAG** - Ask questions, get grounded answers
5. **Custom Prompts** - Control model behavior with prompt templates
