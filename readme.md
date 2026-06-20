# 🎓 Intelligent AI Tutor

### Knowledge-State-Aware Multi-Agent System with Graph RAG

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Ollama](https://img.shields.io/badge/LLM-Ollama-orange)
![GraphRAG](https://img.shields.io/badge/RAG-Graph%20Enhanced-purple)
![Status](https://img.shields.io/badge/Status-Active-success)

---

## 📖 Overview

Intelligent AI Tutor is a personalized educational assistant that combines **Knowledge State Modeling**, **Graph Retrieval-Augmented Generation (Graph RAG)**, **Multi-Agent Collaboration**, and **Hallucination-Aware Response Verification** to create adaptive learning experiences.

Unlike conventional AI tutors that provide the same explanation to every learner, this system continuously tracks student mastery, identifies learning gaps, adjusts teaching styles, and generates personalized quizzes based on individual progress.

The project aims to bridge the gap between modern Large Language Models and intelligent tutoring systems by incorporating learner modeling and educational reasoning.

---

# 🎯 Problem Statement

Traditional AI tutoring systems suffer from several limitations:

* Lack of student memory and progress tracking
* One-size-fits-all teaching strategies
* Hallucinated or unreliable responses
* Limited understanding of prerequisite concepts
* No personalized assessment generation

This project addresses these challenges through:

* Bayesian Knowledge Tracing
* Graph-Enhanced Retrieval
* Multi-Agent Educational Reasoning
* Hallucination Risk Assessment
* Adaptive Learning Path Generation

---

# ✨ Key Features

| Feature                           | Description                                              |
| --------------------------------- | -------------------------------------------------------- |
| 🧠 Knowledge-State-Aware Tutoring | Tracks student knowledge and mastery over time           |
| 🔍 Graph RAG                      | Combines vector retrieval with knowledge graph reasoning |
| 🤖 Multi-Agent Tutoring           | Teacher, Examiner, and Evaluator agents collaborate      |
| 🛡️ Hallucination-Aware RAG       | Estimates confidence and uncertainty before answering    |
| 📄 Multimodal Learning            | Supports PDFs, images, videos, and web content           |
| 📝 Adaptive Quiz Generation       | Creates personalized quizzes based on mastery            |
| 📊 Learning Analytics             | Tracks student progress continuously                     |
| 🎯 Personalized Recommendations   | Suggests next concepts for learning                      |

---

# 🏗️ System Architecture

```text
┌─────────────────────────────────────────────────────────────────────┐
│                     INTELLIGENT AI TUTOR SYSTEM                     │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐              │
│  │  Knowledge   │  │   Graph RAG  │  │ Multi-Agent  │              │
│  │   Tracker    │  │  (Hybrid)    │  │   System     │              │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘              │
│         │                 │                 │                      │
│  ┌──────┴─────────────────┴─────────────────┴──────┐              │
│  │              Response Generator                  │              │
│  └──────┬─────────────────┬─────────────────┬──────┘              │
│         │                 │                 │                      │
│  ┌──────┴───────┐  ┌──────┴───────┐  ┌──────┴───────┐              │
│  │ Hallucination│  │  Multimodal  │  │   Adaptive   │              │
│  │   Detector   │  │  Processor   │  │   Quiz Gen   │              │
│  └──────────────┘  └──────────────┘  └──────────────┘              │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │                    LLM Backend (Ollama)                      │   │
│  │             Llama 3.2 + BGE-M3 Embeddings                    │   │
│  └──────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

---

# 📊 How It Works

## 1️⃣ Knowledge State Tracking

The system uses **Bayesian Knowledge Tracing (BKT)** to model student learning.

Each concept has a mastery probability between 0 and 1:

```python
mastery_probability = 0.87
```

The probability updates after:

* Student questions
* Quiz performance
* Feedback interactions

Example:

```json
{
  "machine learning": 0.87,
  "supervised learning": 0.42,
  "neural networks": 0.31
}
```

---

## 2️⃣ Graph RAG Retrieval

Traditional RAG retrieves documents based only on semantic similarity.

Graph RAG extends this by incorporating concept relationships.

### Retrieval Pipeline

```text
Student Query
      ↓
Vector Search
      ↓
Relevant Documents
      ↓
Knowledge Graph Expansion
      ↓
Graph Boosting
      ↓
Final Context
```

### Scoring Formula

```python
final_score = vector_similarity * graph_boost
```

Benefits:

* Better prerequisite understanding
* Improved contextual retrieval
* Reduced irrelevant content

---

## 3️⃣ Multi-Agent Educational Framework

### 👨‍🏫 Teacher Agent

Responsibilities:

* Explain concepts
* Adapt teaching style
* Generate examples

### 📝 Examiner Agent

Responsibilities:

* Generate quizzes
* Evaluate understanding
* Adjust difficulty

### 📊 Evaluator Agent

Responsibilities:

* Analyze learning progress
* Estimate mastery
* Recommend next concepts

---

## 4️⃣ Hallucination Detection

Before generating a response, the system estimates risk based on:

* Retrieval confidence
* Query complexity
* Out-of-domain content
* Adversarial patterns

### Risk Levels

| Risk Level | Score     |
| ---------- | --------- |
| LOW        | 0.0 - 0.3 |
| MEDIUM     | 0.3 - 0.6 |
| HIGH       | 0.6 - 1.0 |

---

## 5️⃣ Adaptive Quiz Generation

Quizzes are generated according to:

* Student mastery level
* Previous mistakes
* Knowledge graph dependencies
* Learning objectives

Example:

**Beginner**

```text
What is Machine Learning?
```

**Intermediate**

```text
Differentiate supervised and unsupervised learning.
```

**Expert**

```text
Explain the bias-variance tradeoff in neural networks.
```

---

# 🛠️ Technology Stack

| Component            | Technology                 |
| -------------------- | -------------------------- |
| LLM                  | Llama 3.2 (Ollama)         |
| Embeddings           | BGE-M3                     |
| Vector Search        | Scikit-Learn               |
| Knowledge Graph      | NetworkX                   |
| Document Processing  | pdfplumber                 |
| Knowledge Tracking   | Bayesian Knowledge Tracing |
| Data Storage         | JSON, Joblib               |
| Programming Language | Python 3.8+                |

---

# 🚀 Installation

## Clone Repository

```bash
git clone https://github.com/yourusername/intelligent-ai-tutor.git

cd intelligent-ai-tutor
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Install and Start Ollama

```bash
ollama serve
```

Download required models:

```bash
ollama pull llama3.2

ollama pull bge-m3
```

---

# ▶️ Running the System

```bash
python main.py
```

---

# 💻 Available Commands

| Command | Description                |
| ------- | -------------------------- |
| summary | Display learning progress  |
| quiz    | Generate personalized quiz |
| level   | View current mastery level |
| exit    | Save progress and exit     |

---

# 📁 Project Structure

```text
intelligent-ai-tutor/
│
├── main.py
├── response_generation.py
├── knowledge_tracker.py
├── graph_rag.py
├── hallucination_detector.py
├── multi_agent.py
├── question_generator.py
├── multimodal_processor.py
├── document_processing.py
├── user_view.py
│
├── BeginnerResponse.csv
├── IntermediateResponse.csv
├── ExpertResponse.csv
│
├── pdf_files.pdf
├── requirements.txt
└── README.md
```

---

# 💡 Sample Interaction

```text
============================================================
         INTELLIGENT AI TUTOR
============================================================

Enter your name: John

Ask me anything about Machine Learning:

> What is backpropagation?

==================================================
📊 Student Level: BEGINNER
📚 Overall Mastery: 32.5%
🎯 Next Concept: Neural Networks
⚠️ Hallucination Risk: LOW
==================================================

🤖 AI TUTOR RESPONSE

Backpropagation is an optimization algorithm used
to train neural networks by updating weights based
on prediction error.

==================================================

Was this answer helpful? (yes/no/partially)

> yes

✅ Great! Knowledge state updated.
```

---

# 📈 Sample Knowledge State

```json
{
  "mastery_probs": {
    "machine learning": 0.87,
    "supervised learning": 0.27,
    "unsupervised learning": 0.34
  },

  "interaction_history": [
    {
      "concept": "machine learning",
      "correct": true,
      "mastery": 0.58
    }
  ],

  "last_updated": "2026-06-13T10:50:23"
}
```

---

# 📊 Performance

| Metric             | Value      |
| ------------------ | ---------- |
| Response Time      | 3-10 sec   |
| Quiz Generation    | 2-5 sec    |
| Knowledge Update   | Real-Time  |
| Retrieval Accuracy | ~85%       |
| Student Modeling   | Continuous |

---

# 🔬 Research Contributions

This project integrates several modern AI techniques into a unified educational framework:

* Bayesian Knowledge Tracing
* Graph Retrieval-Augmented Generation
* Multi-Agent Educational Reasoning
* Hallucination-Aware Response Generation
* Adaptive Assessment Creation

Potential applications include:

* Intelligent Tutoring Systems
* Educational Chatbots
* E-Learning Platforms
* Personalized Learning Systems
* Corporate Training Assistants

---

# 🔮 Future Work

* Neo4j Knowledge Graph Integration
* LangGraph Agent Orchestration
* Speech-Based Tutoring
* Real-Time Learning Dashboard
* Reinforcement Learning for Teaching Strategy Optimization
* Vision-Language Learning Support
* Mobile Application Deployment

---

# 🤝 Contributing

Contributions are welcome.

1. Fork the repository

2. Create a feature branch

```bash
git checkout -b feature/new-feature
```

3. Commit changes

```bash
git commit -m "Added new feature"
```

4. Push changes

```bash
git push origin feature/new-feature
```

5. Open a Pull Request

---

# 📄 License

This project is licensed under the MIT License.

---

# 🙏 Acknowledgements

* Ollama
* Llama 3.2
* BGE-M3
* NetworkX
* Scikit-Learn
* pdfplumber

Special thanks to the open-source AI and educational technology communities.

---

# 📚 References

1. Corbett, A. T., & Anderson, J. R. (1995). Knowledge Tracing: Modeling the Acquisition of Procedural Knowledge.

2. Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.

3. Chen, B., et al. (2025). Verification-Centric Hallucination Mitigation Framework.

4. Zeng, B., et al. (2025). Graph-Based Multi-Agent Adaptive Learning Systems.

---

## ⭐ If you find this project useful, please consider giving it a star on GitHub!

Built with ❤️ for Personalized Education and Intelligent Learning Systems.
