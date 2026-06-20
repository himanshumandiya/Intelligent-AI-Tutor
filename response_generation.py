# response_generation.py
import requests
import joblib
import numpy as np
import pandas as pd
import json
import os
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity

# Import all modules
from knowledge_tracker import KnowledgeStateTracker
from graph_rag import GraphRAG
from hallucination_detector import HallucinationDetector
from question_generator import AdaptiveQuestionGenerator
from multi_agent import TeacherAgent, ExaminerAgent, EvaluatorAgent
from multimodal_processor import MultimodalProcessor


class ResponseGenerator:
    """Complete intelligent tutoring system integrating all modules"""
    
    def __init__(self, user_id="default_user"):
        self.user_id = user_id
        self.df = None
        self.last_response_data = {}
        
        # Load embeddings
        self.load_embeddings()
        
        # Initialize all modules
        self.knowledge_tracker = KnowledgeStateTracker(user_id)
        self.graph_rag = GraphRAG(self.df, self.knowledge_tracker.knowledge_graph)
        self.hallucination_detector = HallucinationDetector(self.create_embedding)
        self.question_generator = AdaptiveQuestionGenerator()
        self.teacher_agent = TeacherAgent()
        self.examiner_agent = ExaminerAgent()
        self.evaluator_agent = EvaluatorAgent()
        self.multimodal_processor = MultimodalProcessor()
        
        print(" All modules initialized successfully!")
    
    def load_embeddings(self):
        """Load embeddings from file"""
        try:
            if os.path.exists("embeddings.joblib"):
                self.df = joblib.load("embeddings.joblib")
                print(f"Loaded embeddings with {len(self.df)} chunks")
            else:
                print("No embeddings found. Run document processing first.")
                import pandas as pd
                self.df = pd.DataFrame({'embedding': [], 'text': [], 'source': []})
        except Exception as e:
            print(f"Error loading embeddings: {e}")
            import pandas as pd
            self.df = pd.DataFrame({'embedding': [], 'text': [], 'source': []})

    def create_embedding(self, text):
        """Create embedding for text using Ollama"""
        try:
            response = requests.post(
                "http://localhost:11434/api/embed",
                json={"model": "bge-m3", "input": [text]},
                timeout=30
            )
            return response.json()["embeddings"][0]
        except Exception as e:
            print(f" Embedding error: {e}")
            return np.random.randn(768).tolist()

    def ask_llm(self, prompt):
        """Query LLM using Ollama"""
        try:
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": "llama3.2", "prompt": prompt, "stream": False},
                timeout=60
            )
            return response.json()["response"]
        except Exception as e:
            print(f"LLM error: {e}")
            return "I'm having trouble connecting to my AI engine. Please make sure Ollama is running with 'ollama run llama3.2'"

    def retrieve_relevant_chunks(self, query, top_k=5):
        """Retrieve relevant document chunks using Graph RAG"""
        if self.df is None or len(self.df) == 0:
            return []
        
        try:
            query_embedding = self.create_embedding(query)
            
            # Use Graph RAG for retrieval
            next_concept = self.knowledge_tracker.get_next_concept()
            retrieved = self.graph_rag.retrieve_with_graph(
                query_embedding, 
                query_concept=next_concept, 
                top_k=top_k
            )
            
            chunks = []
            for item in retrieved:
                chunks.append({
                    'text': item['chunk']['text'],
                    'similarity': item['vector_score'],
                    'graph_boost': item['graph_boost'],
                    'final_score': item['final_score'],
                    'source': item['chunk'].get('source', 'pdf_files.pdf')
                })
            
            return chunks
        except Exception as e:
            print(f" Retrieval error: {e}")
            return []

    def load_teaching_style(self, level):
        """Load teaching style from CSV or use defaults"""
        try:
            if level == "beginner" and os.path.exists("BeginnerResponse.csv"):
                df = pd.read_csv("BeginnerResponse.csv")
                return df['Answer'].iloc[0][:1000] if len(df) > 0 else None
            elif level == "intermediate" and os.path.exists("IntermediateResponse.csv"):
                df = pd.read_csv("IntermediateResponse.csv")
                return df['Answer'].iloc[0][:1000] if len(df) > 0 else None
            elif level == "expert" and os.path.exists("ExpertResponse.csv"):
                df = pd.read_csv("ExpertResponse.csv")
                return df['Answer'].iloc[0][:1000] if len(df) > 0 else None
        except Exception as e:
            print(f" Could not load teaching style: {e}")
        
        # Default teaching styles
        styles = {
            "beginner": "Use simple language, analogies, and basic examples. Explain every technical term.",
            "intermediate": "Assume basic knowledge. Use technical terms with brief explanations.",
            "expert": "Use advanced terminology. Focus on nuances, edge cases, and deeper insights."
        }
        return styles.get(level, styles["beginner"])

    def respond_to_user(self, query, level=None):
        """Generate response with all features integrated"""
        
        print("\n" + "=" * 50)
        print(" AI TUTOR - MULTI-AGENT SYSTEM")
        print("=" * 50)
        
        # Get knowledge state
        if level is None:
            level = self.knowledge_tracker.get_recommended_level()
        
        mastery = self.knowledge_tracker.get_mastery_summary()
        next_concept = self.knowledge_tracker.get_next_concept()
        
        print(f"Student Level: {level.upper()}")
        print(f" Overall Mastery: {mastery['overall_mastery']*100:.1f}%")
        if next_concept:
            print(f" Next concept: {next_concept}")
        
        # Retrieve chunks with Graph RAG
        chunks = self.retrieve_relevant_chunks(query)
        
        # Check hallucination risk
        risk = self.hallucination_detector.check_hallucination_risk(query, chunks)
        print(f"Hallucination Risk: {risk['risk_level']}")
        if risk['risk_factors']:
            for factor in risk['risk_factors']:
                print(f"   - {factor}")
        
        # Build context
        context = ""
        if chunks:
            print("\n Retrieved chunks:\n")
            for i, chunk in enumerate(chunks[:3], 1):
                print(f"  {i}. Score: {chunk['final_score']:.3f}")
                print(f"     {chunk['text'][:100]}...\n")
                context += chunk['text'] + "\n\n"
        
        # Get multimodal context
        multimodal = self.multimodal_processor.integrate_multimodal_context(query, context)
        if multimodal.get('web_results'):
            context += f"\nWeb Search Results: {multimodal['web_results']}\n"
        
        # Load teaching style
        teaching_style = self.load_teaching_style(level)
        
        # Build prompt with knowledge context
        knowledge_context = f"""
Student Knowledge State:
- Level: {level}
- Mastery: {mastery['overall_mastery']*100:.1f}%
- Mastered: {', '.join(mastery['mastered_concepts'][:3]) or 'None'}
- Needs Work: {', '.join(mastery['struggling_concepts'][:3]) or 'None'}
"""

        confidence_note = ""
        if risk['risk_level'] == "HIGH":
            confidence_note = "\n Note: I'm not fully confident about this answer. Please verify important information.\n"
        
        prompt = f"""You are an intelligent AI tutor.

{knowledge_context}

Teaching Style: {teaching_style}

Context: {context[:3000]}

Student Question: {query}
{confidence_note}

Instructions:
- Adapt to student's level
- Explain clearly with examples
- If uncertain, say so honestly
- Be encouraging

Answer:"""
        
        print(" Teacher Agent generating response...\n")
        answer = self.ask_llm(prompt)
        
        # Verify response grounding
        if chunks:
            verification = self.hallucination_detector.verify_response(answer, chunks)
            if not verification['is_grounded'] and verification['confidence'] < 0.5:
                answer = f"[Note: I'm less confident about this answer]\n\n{answer}"
        
        self.last_response_data = {
            'query': query,
            'response': answer,
            'level': level,
            'risk_level': risk['risk_level']
        }
        
        return answer

    def update_knowledge_from_feedback(self, question, response, was_helpful):
        """Update knowledge state based on student feedback"""
        concepts = ['machine learning', 'neural networks', 'regression', 'classification', 
                   'clustering', 'supervised', 'unsupervised', 'backpropagation', 
                   'gradient descent', 'deep learning', 'pca', 'svm']
        
        updated = False
        for concept in concepts:
            if concept.lower() in question.lower():
                self.knowledge_tracker.update_mastery(concept, was_helpful)
                print(f" Updated mastery for '{concept}': {'✅' if was_helpful else '🔄'}")
                updated = True
                break
        
        if not updated:
            # Update first struggling concept
            struggling = self.knowledge_tracker.get_mastery_summary()['struggling_concepts']
            if struggling:
                self.knowledge_tracker.update_mastery(struggling[0], was_helpful)
                print(f" Updated mastery for '{struggling[0]}': {'✅' if was_helpful else '🔄'}")
    
    def get_student_summary(self):
        """Get complete student summary"""
        mastery = self.knowledge_tracker.get_mastery_summary()
        
        summary = f"""
{'='*60}
YOUR LEARNING PROGRESS
{'='*60}

Student: {self.user_id}
Current Level: {mastery['recommended_level'].upper()}
Overall Mastery: {mastery['overall_mastery']*100:.1f}%
Interactions: {mastery['total_interactions']}

Mastered ({len(mastery['mastered_concepts'])}):
{', '.join(mastery['mastered_concepts'][:5]) or 'None'}

Needs Review ({len(mastery['struggling_concepts'])}):
{', '.join(mastery['struggling_concepts'][:5]) or 'None'}

Next Topic: {mastery['next_concept'] or 'Keep learning!'}
{'='*60}
"""
        return summary
    
    def generate_quiz(self, num_questions=3):
        """Generate personalized quiz"""
        mastery = self.knowledge_tracker.get_mastery_summary()
        
        if mastery['struggling_concepts']:
            topics = mastery['struggling_concepts'][:num_questions]
        else:
            topics = ['machine learning', 'supervised learning', 'neural networks'][:num_questions]
        
        level = mastery['recommended_level']
        
        # Use question generator for better quizzes
        try:
            quiz_data = self.question_generator.generate_quiz(topics, level, num_questions)
            if quiz_data.get('questions'):
                return self._format_quiz_json(quiz_data)
        except:
            pass
        
        # Fallback to simple quiz
        quiz = f"""
PERSONALIZED QUIZ (Level: {level.upper()})
{'='*50}

"""
        for i, topic in enumerate(topics, 1):
            quiz += f"Q{i}. Explain '{topic}' in your own words.\n"
            quiz += f"   • Definition\n"
            quiz += f"   • One example\n"
            quiz += f"   • Why it matters\n\n"
        
        quiz += "💡 Ask me to check your answers!"
        return quiz
    
    def _format_quiz_json(self, quiz_data):
        """Format JSON quiz for display"""
        result = f"\nQUIZ\n{'='*50}\n"
        for q in quiz_data.get('questions', []):
            result += f"\nQ{q['id']}: {q['text']}\n"
            if q.get('options'):
                for opt in q['options']:
                    result += f"   {opt}\n"
            result += f"   (Answer: {q.get('correct_answer', 'N/A')})\n"
        return result
    
    def get_learning_path(self, target_concept):
        """Get learning path to master a concept"""
        path = self.graph_rag.get_learning_path(target_concept)
        if path:
            result = f"\nEARNING PATH for '{target_concept}':\n{'='*50}\n"
            for i, concept in enumerate(path, 1):
                result += f"{i}. {concept}\n"
            return result
        return f"\nLearning path for '{target_concept}': Start with fundamentals!\n"


# For backward compatibility with older main.py
class KnowledgeStateTracker_Legacy(KnowledgeStateTracker):
    pass