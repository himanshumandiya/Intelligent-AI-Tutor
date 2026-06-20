# graph_rag.py
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx

class GraphRAG:
    """Hybrid vector search + knowledge graph retrieval"""
    
    def __init__(self, embeddings_df, knowledge_graph):
        self.df = embeddings_df
        self.knowledge_graph = knowledge_graph
        self.graph = self._build_graph()
    
    def _build_graph(self):
        """Build NetworkX graph from knowledge graph"""
        G = nx.DiGraph()
        for concept, info in self.knowledge_graph.items():
            G.add_node(concept, category=info.get('category', 'unknown'))
            for prereq in info.get('prerequisites', []):
                G.add_edge(prereq, concept)
        return G
    
    def retrieve_with_graph(self, query_embedding, query_concept=None, top_k=5):
        """Hybrid retrieval: vector similarity + graph proximity"""
        
        # Check if dataframe is empty
        if self.df is None or len(self.df) == 0:
            return []
        
        try:
            # Vector similarity retrieval
            embeddings = np.vstack(self.df['embedding'].values)
            similarities = cosine_similarity(embeddings, [query_embedding]).flatten()
            
            top_indices = similarities.argsort()[::-1][:top_k * 2]
            
            # Score chunks with graph knowledge
            chunk_scores = []
            for idx in top_indices:
                chunk = self.df.iloc[idx]
                vector_score = similarities[idx]
                
                # Boost score based on graph relevance
                graph_boost = 1.0
                if query_concept:
                    chunk_concepts = self._extract_concepts_from_text(chunk['text'])
                    for concept in chunk_concepts:
                        if concept in self.graph:
                            try:
                                distance = nx.shortest_path_length(self.graph, concept, query_concept)
                                graph_boost += 0.1 / (distance + 1)
                            except:
                                pass
                
                final_score = vector_score * graph_boost
                chunk_scores.append({
                    'chunk': chunk,
                    'vector_score': float(vector_score),
                    'graph_boost': float(graph_boost),
                    'final_score': float(final_score),
                    'idx': int(idx)
                })
            
            chunk_scores.sort(key=lambda x: x['final_score'], reverse=True)
            return chunk_scores[:top_k]
        except Exception as e:
            print(f"Graph RAG error: {e}")
            return []
    
    def _extract_concepts_from_text(self, text):
        """Extract concepts from text using keyword matching"""
        concepts = []
        text_lower = text.lower()
        for concept in self.knowledge_graph.keys():
            if concept.lower() in text_lower:
                concepts.append(concept)
        return concepts
    
    def get_learning_path(self, target_concept):
        """Find optimal learning path through knowledge graph"""
        try:
            if target_concept not in self.graph:
                return [target_concept]
            ancestors = nx.ancestors(self.graph, target_concept)
            path = list(ancestors) + [target_concept]
            return path
        except:
            return [target_concept]