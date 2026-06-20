# multi_agent.py
import requests
import numpy as np

class TeacherAgent:
    """Responsible for explaining concepts"""
    
    def __init__(self, llm_endpoint="http://localhost:11434/api/generate"):
        self.endpoint = llm_endpoint
    
    def explain(self, concept, level, context, student_state):
        prompt = f"""You are a TEACHER AGENT in a multi-agent tutoring system.

Student Level: {level}
Student Mastery: {student_state.get('mastery_summary', 'Unknown')}

Concept to Teach: {concept}

Context: {context[:2000]}

Teaching Guidelines:
- Explain concepts clearly based on student level
- Use analogies and examples
- Check for understanding
- Be patient and encouraging

Your Explanation:"""
        
        return self._call_llm(prompt)
    
    def _call_llm(self, prompt):
        response = requests.post(self.endpoint, json={
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False
        })
        return response.json()["response"]


class ExaminerAgent:
    """Generates questions to test understanding"""
    
    def __init__(self, llm_endpoint="http://localhost:11434/api/generate"):
        self.endpoint = llm_endpoint
    
    def generate_question(self, concept, level, difficulty=0.5):
        prompt = f"""You are an EXAMINER AGENT. Generate a test question.

Concept: {concept}
Student Level: {level}
Difficulty (0-1): {difficulty}

Requirements:
- Question should match student level
- Include multiple choice or open-ended format
- Test core understanding

Question:"""
        
        response = requests.post(self.endpoint, json={
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False
        })
        return response.json()["response"]
    
    def evaluate_answer(self, question, student_answer, expected_concepts):
        prompt = f"""You are an EXAMINER AGENT. Evaluate this answer.

Question: {question}
Student Answer: {student_answer}
Expected Concepts: {expected_concepts}

Evaluate:
- Correctness (0-100)
- Key concepts covered
- Areas for improvement

Output as JSON: {{"score": 0-100, "feedback": "...", "concepts_mastered": []}}"""
        
        response = requests.post(self.endpoint, json={
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False
        })
        return response.json()["response"]


class EvaluatorAgent:
    """Evaluates overall learning progress"""
    
    def __init__(self):
        self.performance_history = []
    
    def evaluate_progress(self, student_state, exam_results):
        """Evaluate overall learning progress"""
        mastery = student_state.get('mastery_probs', {})
        avg_mastery = np.mean(list(mastery.values())) if mastery else 0
        
        progress = {
            'overall_score': avg_mastery * 100,
            'concepts_mastered': sum(1 for m in mastery.values() if m > 0.7),
            'concepts_struggling': sum(1 for m in mastery.values() if m < 0.4),
            'recommendations': []
        }
        
        # Generate recommendations
        if avg_mastery < 0.4:
            progress['recommendations'].append("Focus on foundational concepts")
        elif avg_mastery < 0.7:
            progress['recommendations'].append("Continue with current pace")
        else:
            progress['recommendations'].append("Ready for advanced topics")
        
        self.performance_history.append(progress)
        return progress