import { createClient } from '@/integrations/supabase/client';
import type { Database } from '@/integrations/supabase/types';

const supabase = createClient();

export interface RagDocument {
  id: string;
  content: string;
  embedding: number[];
  metadata?: Record<string, any>;
}

/**
 * Store a document with its embedding for later retrieval.
 */
export async function storeRagDocument(doc: Omit<RagDocument, 'id'>): Promise<string> {
  const { data, error } = await supabase
    .from('rag_documents')
    .insert([
      {
        content: doc.content,
        embedding: doc.embedding,
        metadata: doc.metadata ?? null,
      },
    ])
    .select('id')
    .single();

  if (error) {
    console.error('Error storing RAG document:', error);
    throw error;
  }
  return data.id;
}

/**
 * Retrieve top-k similar documents based on cosine similarity.
 * Requires the `match_rag_documents` SQL function in Supabase.
 */
export async function retrieveSimilarDocuments(
  queryEmbedding: number[],
  matchCount = 5,
  filter?: Record<string, any>
): Promise<RagDocument[]> {
  const { data, error } = await supabase
    .rpc('match_rag_documents', {
      query_embedding: queryEmbedding,
      match_count: matchCount,
      filter: filter ?? {},
    });

  if (error) {
    console.error('Error retrieving similar documents:', error);
    throw error;
  }
  return data as RagDocument[];
}

/**
 * Helper to generate embeddings using an external service (e.g., OpenAI).
 * Replace with your preferred embedding provider.
 */
export async function generateEmbedding(text: string): Promise<number[]> {
  // Example using OpenAI API (you need to set OPENAI_API_KEY in env)
  const response = await fetch('https://api.openai.com/v1/embeddings', {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${import.meta.env.VITE_OPENAI_API_KEY}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      model: 'text-embedding-ada-002',
      input: text,
    }),
  });

  if (!response.ok) {
    throw new Error(`Embedding request failed: ${response.statusText}`);
  }

  const json = await response.json();
  return json.data[0].embedding;
}