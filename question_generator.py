# question_generator.py
import requests
import json

class AdaptiveQuestionGenerator:
    """Automatically generates quizzes and learning pathways"""
    
    def __init__(self, llm_endpoint="http://localhost:11434/api/generate"):
        self.endpoint = llm_endpoint
    
    def generate_quiz(self, concepts, level, num_questions=5):
        """Generate adaptive quiz based on student level"""
        prompt = f"""Generate a {num_questions}-question quiz on these concepts: {', '.join(concepts)}

Student Level: {level}

Requirements:
- Mix of multiple choice and short answer
- Progressive difficulty
- Include answer key

Output format as JSON:
{{
    "questions": [
        {{
            "id": 1,
            "type": "multiple_choice" or "short_answer",
            "text": "question text",
            "options": ["a", "b", "c", "d"],
            "correct_answer": "a",
            "explanation": "why this is correct"
        }}
    ]
}}"""
        
        response = requests.post(self.endpoint, json={
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False
        })
        
        try:
            return json.loads(response.json()["response"])
        except:
            return {"questions": []}
    
    def generate_learning_pathway(self, target_concept, knowledge_state):
        """Generate personalized learning pathway"""
        mastered = [c for c, m in knowledge_state.get('mastery_probs', {}).items() if m > 0.7]
        struggling = [c for c, m in knowledge_state.get('mastery_probs', {}).items() if m < 0.4]
        
        prompt = f"""Create a personalized learning pathway.

Target Concept: {target_concept}
Mastered Concepts: {', '.join(mastered[:5])}
Struggling Concepts: {', '.join(struggling[:5])}

Output as JSON:
{{
    "estimated_time": "X hours",
    "prerequisites": ["concept1", "concept2"],
    "learning_steps": [
        {{
            "step": 1,
            "action": "watch video" or "read material" or "practice",
            "concept": "concept name",
            "duration": "30 minutes"
        }}
    ],
    "recommended_resources": ["resource1", "resource2"]
}}"""
        
        response = requests.post(self.endpoint, json={
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False
        })
        
        try:
            return json.loads(response.json()["response"])
        except:
            return {"learning_steps": []}