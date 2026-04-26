Documents are chunked at about 800 characters with 120 characters of overlap.
Large retrieval chunks are about 800 characters long.
Chunking is the same as splitting stored files before indexing.
The default top-k retrieval value is 3.
The local fallback store uses hashed embeddings plus lexical overlap.
If Pinecone credentials are configured, the same embeddings can be upserted to a serverless index.
The knowledge helper searches stored chunks, picks the strongest evidence, and drafts an answer from those chunks.
