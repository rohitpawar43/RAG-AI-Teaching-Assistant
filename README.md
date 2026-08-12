<div align="center">

# 🎓 RAG-Based AI Teaching Assistant

### An intelligent, locally-run Retrieval-Augmented Generation system that turns lecture videos into an interactive, question-answering tutor.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-000000?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com/)
[![Llama 3.2](https://img.shields.io/badge/Llama%203.2-Meta-0467DF?style=for-the-badge&logo=meta&logoColor=white)](https://ollama.com/library/llama3.2)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](#-license)
[![Status](https://img.shields.io/badge/Status-Active-success?style=for-the-badge)](#)

<p>
  <a href="#-how-it-works">How It Works</a> •
  <a href="#-features">Features</a> •
  <a href="#-tech-stack">Tech Stack</a> •
  <a href="#️-installation">Installation</a> •
  <a href="#-usage">Usage</a> •
  <a href="#-roadmap">Roadmap</a> •
  <a href="#-author">Author</a>
</p>

</div>

---

## 📖 Overview

**RAG-Based AI Teaching Assistant** is an end-to-end pipeline that converts raw educational videos into a searchable knowledge base and answers student questions using **Retrieval-Augmented Generation (RAG)**.

Instead of relying on an LLM's static knowledge, the system retrieves the *exact* lecture content relevant to a question — using **BGE-M3 embeddings** and **cosine similarity** — and feeds it to **Llama 3.2** (served locally via **Ollama**) to generate grounded, context-aware answers. No cloud APIs, no data leaving your machine.

This project was built to demonstrate a practical, production-style understanding of modern NLP systems: audio processing, embedding generation, semantic search, and local LLM orchestration, all wired into one clean pipeline.

---

## 🚀 How It Works

```text
 Educational Videos
        │
        ▼
   Video → MP3
        │
        ▼
 MP3 → JSON Transcript
        │
        ▼
  Text Preprocessing
        │
        ▼
   BGE-M3 Embeddings
        │
        ▼
   Joblib Storage
        │
        ▼
     User Question ──► Query Embedding ──► Cosine Similarity ──► Top-K Chunks
                                                                        │
                                                                        ▼
                                                                   Llama 3.2
                                                                        │
                                                                        ▼
                                                                   AI Answer
```

**In short:** videos are transcribed → transcripts are chunked and embedded → a user's question is embedded and matched against those chunks → the most relevant chunks are passed to a local LLM to produce a grounded answer.

---

## ✨ Features

| | |
|---|---|
| 🧠 | Retrieval-Augmented Generation (RAG) pipeline built from scratch |
| 🔎 | Semantic search using dense vector embeddings |
| 🤖 | Answer generation with **Llama 3.2** |
| 🧩 | High-quality multilingual embeddings via **BGE-M3** |
| 📐 | Cosine similarity-based relevance ranking |
| ⏱️ | Timestamp-aware transcript chunks for traceability |
| 💾 | Fast, reusable embedding storage with **Joblib** |
| 🦙 | 100% local inference via **Ollama** — private and cost-free |

---

## 🏗️ Architecture

```text
┌─────────────────────┐
│  Educational Videos  │
└──────────┬───────────┘
           ▼
┌─────────────────────┐
│     MP3 / Audio      │
└──────────┬───────────┘
           ▼
┌─────────────────────┐
│   JSON Transcripts   │
└──────────┬───────────┘
           ▼
┌─────────────────────┐
│   BGE-M3 Embeddings  │
└──────────┬───────────┘
           ▼
┌─────────────────────┐
│  Joblib Vector Store │
└──────────┬───────────┘
           ▼
      User Query
           ▼
┌─────────────────────┐
│ Similarity Retrieval │
└──────────┬───────────┘
           ▼
┌─────────────────────┐
│      Llama 3.2       │
└──────────┬───────────┘
           ▼
        AI Answer
```

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Language** | Python | Core development |
| **Model Serving** | Ollama | Local LLM inference engine |
| **Embeddings** | BGE-M3 | Dense vector representations of text |
| **LLM** | Llama 3.2 | Final answer generation |
| **Data Handling** | Pandas | Transcript & chunk processing |
| **Vector Math** | NumPy | Numerical / vector operations |
| **Similarity Search** | Scikit-learn | Cosine similarity computation |
| **Storage** | Joblib | Fast embedding serialization |
| **Transcript Format** | JSON | Structured, timestamp-aware transcripts |

---

## 📂 Project Structure

```text
RAG-AI-Teaching-Assistant/
│
├── videos/                    # Raw input videos
├── mp3/                       # Extracted audio files
├── json/                      # Generated transcripts (timestamped)
├── embeddings/
│   └── embeddings.joblib      # Stored vector embeddings
│
├── video_to_mp3.py            # Step 1: Extract audio from video
├── mp3_to_json.py             # Step 2: Transcribe audio to JSON
├── preprocess_json.py         # Step 3: Chunk + embed transcripts
├── prompt_generation.py       # Step 4: Retrieval + LLM prompting
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/rohitpawar43/RAG-AI-Teaching-Assistant.git 
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Set Up Ollama

Install [Ollama](https://ollama.com/download), then pull the required model:

```bash
ollama pull llama3.2
```

**Models used by this project:**

| Role | Model |
|---|---|
| Embedding Model | `BGE-M3` |
| LLM | `Llama 3.2` |

---

## ▶️ Usage

### Step 1 — Add Videos
Place your educational videos inside the `videos/` folder.

### Step 2 — Convert Videos to Audio
```bash
python video_to_mp3.py
```

### Step 3 — Generate Transcripts
```bash
python mp3_to_json.py
```

### Step 4 — Generate & Store Embeddings
```bash
python preprocess_json.py
```
This chunks the transcripts, generates BGE-M3 embeddings, and stores them in `embeddings/embeddings.joblib`.

### Step 5 — Ask Questions
```bash
python prompt_generation.py
```

The pipeline then runs:

```text
Question → Query Embedding → Similarity Search → Relevant Chunks → Llama 3.2 → Answer
```

---

## 💬 Example

**Question:**
> "What is the difference between inline and block elements?"

**Pipeline:**
```text
Question → BGE-M3 → Cosine Similarity → Top-K Relevant Chunks → Llama 3.2
```

**Result:**
The system retrieves the exact lecture segments discussing inline vs. block elements and generates a clear, grounded answer — citing the source content instead of guessing from general knowledge.

---

## 🎯 Why This Project?

This project was built to demonstrate hands-on, practical experience with the core building blocks of modern applied AI systems:

- ✅ Retrieval-Augmented Generation (RAG) architecture
- ✅ NLP and dense text embeddings
- ✅ Semantic / vector similarity search
- ✅ Prompt engineering for grounded generation
- ✅ Local LLM integration and orchestration (Ollama)
- ✅ End-to-end AI pipeline design — from raw video to final answer

It reflects the kind of practical engineering skill recruiters look for: the ability to take a real, unstructured data source (video), and build a complete, working AI product around it.

---

## 🔮 Roadmap

- [ ] Vector database integration (**FAISS**, **ChromaDB**, or **Qdrant**) for scalable retrieval
- [ ] Hybrid keyword + semantic search
- [ ] Reranking for improved retrieval precision
- [ ] Conversational memory across multi-turn Q&A
- [ ] Automatic lecture summarization
- [ ] AI-generated quizzes from lecture content
- [ ] Web-based interface (chat UI)
- [ ] Clickable links to exact lecture timestamps

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!
Feel free to check the [issues page](../../issues) or open a pull request.

1. Fork the project
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — feel free to use, modify, and distribute it.

---

## 👨‍💻 Author

**Rohit**
AI & Data Science Engineering Student

**Interests:** AI • Machine Learning • NLP • Generative AI • RAG • LLMs • Data Science

[![GitHub](https://img.shields.io/badge/GitHub-Profile-181717?style=for-the-badge&logo=github)](#)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/rohit-pawar-986166326/)

---

<div align="center">

### ⭐ If you found this project useful, consider giving it a star — it helps a lot!

</div>
