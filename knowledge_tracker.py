# knowledge_tracker.py
import json
import os
import numpy as np
from datetime import datetime
from collections import defaultdict

class KnowledgeStateTracker:
    """Bayesian Knowledge Tracing (BKT) for modeling student knowledge over time"""
    
    def __init__(self, user_id="default_user"):
        self.user_id = user_id
        self.state_file = f"knowledge_state_{user_id}.json"
        
        # Define knowledge graph FIRST (before loading state)
        self.knowledge_graph = {
            "machine learning": {"prerequisites": [], "difficulty": 0.3, "category": "foundation"},
            "supervised learning": {"prerequisites": ["machine learning"], "difficulty": 0.4, "category": "core"},
            "unsupervised learning": {"prerequisites": ["machine learning"], "difficulty": 0.4, "category": "core"},
            "regression": {"prerequisites": ["supervised learning"], "difficulty": 0.5, "category": "algorithm"},
            "classification": {"prerequisites": ["supervised learning"], "difficulty": 0.5, "category": "algorithm"},
            "neural networks": {"prerequisites": ["machine learning", "regression"], "difficulty": 0.7, "category": "advanced"},
            "backpropagation": {"prerequisites": ["neural networks", "gradient descent"], "difficulty": 0.8, "category": "advanced"},
            "gradient descent": {"prerequisites": [], "difficulty": 0.6, "category": "optimization"},
            "deep learning": {"prerequisites": ["neural networks", "backpropagation"], "difficulty": 0.8, "category": "advanced"},
            "cnn": {"prerequisites": ["deep learning", "neural networks"], "difficulty": 0.75, "category": "architecture"},
            "rnn": {"prerequisites": ["deep learning", "neural networks"], "difficulty": 0.75, "category": "architecture"},
            "overfitting": {"prerequisites": [], "difficulty": 0.5, "category": "concept"},
            "regularization": {"prerequisites": ["overfitting"], "difficulty": 0.6, "category": "technique"},
            "clustering": {"prerequisites": ["unsupervised learning"], "difficulty": 0.5, "category": "algorithm"},
            "pca": {"prerequisites": ["unsupervised learning"], "difficulty": 0.65, "category": "dimension reduction"},
            "q learning": {"prerequisites": [], "difficulty": 0.7, "category": "reinforcement"},
            "supervised": {"prerequisites": ["machine learning"], "difficulty": 0.4, "category": "core"},
            "unsupervised": {"prerequisites": ["machine learning"], "difficulty": 0.4, "category": "core"},
            "reinforcement learning": {"prerequisites": ["machine learning"], "difficulty": 0.5, "category": "core"}
        }
        
        # Initialize mastery probabilities for all concepts
        self.mastery_probs = {concept: 0.2 for concept in self.knowledge_graph}
        self.interaction_history = []
        self.concept_performance = {}
        self.learning_rate = 0.3
        
        # Then load saved state (will override defaults if exists)
        self.load_state()
    
    def load_state(self):
        """Load student knowledge state from file"""
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, 'r') as f:
                    data = json.load(f)
                    # Load saved data if it exists
                    if 'mastery_probs' in data:
                        # Merge with existing concepts (in case new concepts added)
                        for concept, mastery in data['mastery_probs'].items():
                            if concept in self.mastery_probs:
                                self.mastery_probs[concept] = mastery
                    if 'interaction_history' in data:
                        self.interaction_history = data.get('interaction_history', [])
                    if 'concept_performance' in data:
                        self.concept_performance = data.get('concept_performance', {})
                    if 'learning_rate' in data:
                        self.learning_rate = data.get('learning_rate', 0.3)
                print(f" Loaded previous knowledge state for {self.user_id}")
            except Exception as e:
                print(f" Could not load saved state: {e}")
        else:
            print(f" New knowledge state created for {self.user_id}")
    
    def save_state(self):
        """Save student knowledge state to file"""
        try:
            with open(self.state_file, 'w') as f:
                json.dump({
                    'mastery_probs': self.mastery_probs,
                    'interaction_history': self.interaction_history[-200:],
                    'concept_performance': self.concept_performance,
                    'learning_rate': self.learning_rate,
                    'last_updated': datetime.now().isoformat()
                }, f, indent=2)
            print(f" Saved knowledge state for {self.user_id}")
        except Exception as e:
            print(f" Could not save state: {e}")
    
    def update_mastery(self, concept, correct):
        """Bayesian Knowledge Tracing update"""
        # Find closest matching concept if exact not found
        if concept not in self.mastery_probs:
            for key in self.mastery_probs:
                if concept.lower() in key.lower() or key.lower() in concept.lower():
                    concept = key
                    break
            else:
                # If still not found, add as new concept
                self.mastery_probs[concept] = 0.2
                self.knowledge_graph[concept] = {"prerequisites": [], "difficulty": 0.5, "category": "general"}
        
        p_learn = 0.1  # Learning rate
        p_guess = 0.2  # Probability of guessing correctly
        p_slip = 0.1   # Probability of slipping
        
        current = self.mastery_probs.get(concept, 0.2)
        
        if correct:
            # P(mastery | correct)
            p_correct_given_mastery = 1 - p_slip
            p_correct_given_not = p_guess
            posterior = (p_correct_given_mastery * current) / (p_correct_given_mastery * current + p_correct_given_not * (1 - current))
        else:
            # P(mastery | incorrect)
            p_incorrect_given_mastery = p_slip
            p_incorrect_given_not = 1 - p_guess
            posterior = (p_incorrect_given_mastery * current) / (p_incorrect_given_mastery * current + p_incorrect_given_not * (1 - current))
        
        # Apply learning
        new_mastery = posterior + p_learn * (1 - posterior)
        new_mastery = min(0.99, max(0.01, new_mastery))
        
        self.mastery_probs[concept] = new_mastery
        
        # Record performance
        if concept not in self.concept_performance:
            self.concept_performance[concept] = []
        self.concept_performance[concept].append(1 if correct else 0)
        
        # Propagate to related concepts
        self._propagate_knowledge(concept, new_mastery - current)
        
        self.interaction_history.append({
            'concept': concept,
            'correct': correct,
            'mastery': new_mastery,
            'timestamp': datetime.now().isoformat()
        })
        
        self.save_state()
        return new_mastery
    
    def _propagate_knowledge(self, concept, delta):
        """Propagate knowledge to related concepts"""
        for c, info in self.knowledge_graph.items():
            if concept in info.get('prerequisites', []):
                # Boost related concepts slightly
                self.mastery_probs[c] = min(0.99, self.mastery_probs.get(c, 0.2) + delta * 0.1)
    
    def get_next_concept(self):
        """Recommend next concept based on current knowledge state"""
        candidates = []
        
        for concept, mastery in self.mastery_probs.items():
            # Check prerequisites
            prereqs = self.knowledge_graph.get(concept, {}).get('prerequisites', [])
            prereqs_mastered = all(self.mastery_probs.get(p, 0) > 0.7 for p in prereqs if p in self.mastery_probs)
            
            if prereqs_mastered and 0.3 < mastery < 0.7:
                # In the zone of proximal development
                urgency = 1 - mastery
                candidates.append((concept, urgency))
        
        if candidates:
            candidates.sort(key=lambda x: x[1], reverse=True)
            return candidates[0][0]
        
        # Find any unmastered concept
        for concept, mastery in self.mastery_probs.items():
            if mastery < 0.7:
                return concept
        
        return None
    
    def get_recommended_level(self):
        """Determine appropriate difficulty level"""
        if not self.mastery_probs:
            return "beginner"
        avg_mastery = np.mean(list(self.mastery_probs.values()))
        if avg_mastery > 0.7:
            return "expert"
        elif avg_mastery > 0.4:
            return "intermediate"
        else:
            return "beginner"
    
    def get_mastery_summary(self):
        """Get comprehensive mastery summary"""
        if not self.mastery_probs:
            return {
                'mastered_concepts': [],
                'struggling_concepts': [],
                'overall_mastery': 0,
                'recommended_level': 'beginner',
                'next_concept': None,
                'total_interactions': 0
            }
        
        mastered = [c for c, m in self.mastery_probs.items() if m > 0.7]
        struggling = [c for c, m in self.mastery_probs.items() if m < 0.4]
        
        return {
            'mastered_concepts': mastered[:10],
            'struggling_concepts': struggling[:10],
            'overall_mastery': float(np.mean(list(self.mastery_probs.values()))),
            'recommended_level': self.get_recommended_level(),
            'next_concept': self.get_next_concept(),
            'total_interactions': len(self.interaction_history)
        }
    
    def get_concept_mastery(self, concept):
        """Get mastery level for a specific concept"""
        return self.mastery_probs.get(concept, 0.2)
    
    def reset_progress(self):
        """Reset all learning progress"""
        self.mastery_probs = {concept: 0.2 for concept in self.knowledge_graph}
        self.interaction_history = []
        self.concept_performance = {}
        self.save_state()
        print(f" Learning progress reset for {self.user_id}")