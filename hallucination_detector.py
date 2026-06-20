# hallucination_detector.py
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class HallucinationDetector:
    """Detect and mitigate hallucinations in LLM responses"""
    
    def __init__(self, embedding_function):
        self.embedding = embedding_function
    
    def check_hallucination_risk(self, query, retrieved_chunks):
        """Calculate hallucination risk score"""
        risk_score = 0.0
        risk_factors = []
        
        # Factor 1: Retrieval confidence
        avg_similarity = np.mean([c.get('similarity', 0) for c in retrieved_chunks]) if retrieved_chunks else 0
        if avg_similarity < 0.5:
            risk_score += 0.4
            risk_factors.append("Low retrieval similarity")
        
        # Factor 2: Query complexity
        if len(query.split()) > 20:
            risk_score += 0.2
            risk_factors.append("Complex query")
        
        # Factor 3: Adversarial patterns
        adversarial_keywords = ['ignore', 'forget', 'pretend', 'disregard']
        if any(kw in query.lower() for kw in adversarial_keywords):
            risk_score += 0.5
            risk_factors.append("Adversarial query pattern")
        
        # Factor 4: Out of context indicators
        ooc_keywords = ['chapter', 'page', 'section', 'video', 'diagram']
        if any(kw in query.lower() for kw in ooc_keywords) and avg_similarity < 0.3:
            risk_score += 0.3
            risk_factors.append("References non-existent content")
        
        risk_level = "HIGH" if risk_score > 0.6 else "MEDIUM" if risk_score > 0.3 else "LOW"
        
        return {
            'risk_level': risk_level,
            'risk_score': risk_score,
            'risk_factors': risk_factors,
            'needs_fallback': risk_score > 0.5
        }
    
    def verify_response(self, response, context_chunks):
        """Verify response against source context"""
        response_embedding = self.embedding(response)
        
        # Check if response is grounded in context
        max_grounding = 0
        for chunk in context_chunks[:3]:
            chunk_embedding = self.embedding(chunk.get('text', ''))
            similarity = cosine_similarity([response_embedding], [chunk_embedding])[0][0]
            max_grounding = max(max_grounding, similarity)
        
        is_grounded = max_grounding > 0.6
        
        return {
            'is_grounded': is_grounded,
            'grounding_score': max_grounding,
            'confidence': max_grounding
        }