# 🦷 DentalAI

An AI-powered multimodal dental assistant that combines **Retrieval-Augmented Generation (RAG)** with **Google Gemini API** to answer dental queries and analyze dental X-ray (OPG) images. The application provides educational, AI-assisted responses using a curated dental knowledge base and multimodal image understanding.

---

## ✨ Features

- 💬 AI-powered dental question answering using Retrieval-Augmented Generation (RAG)
- 📚 Semantic knowledge retrieval with FAISS vector database
- 🦷 Dental OPG X-ray image analysis using Google Gemini Vision
- 🤖 Google Gemini API integration
- ⚡ Interactive Streamlit web application
- 🔍 Context-aware retrieval from curated dental knowledge
- 🛡️ Safety-focused responses with medical disclaimer

---

## 🛠️ Tech Stack

- Python
- Streamlit
- LangChain
- Google Gemini 3.5 Flash-Lite
- FAISS
- Pandas
- Pillow (PIL)
- python-dotenv

---

## 📂 Project Structure

```text
DentalAI/
│
├── src/
│   ├── agentic_multimodal_chain.py
│   ├── create_vector_db.py
│   ├── evaluation.py
│   ├── image_processor.py
│   ├── prompts.py
│   ├── rag_chain.py
│   ├── retriever.py
│   └── safety.py
│
├── app.py
├── requirements.txt
├── dataset_new.csv
├── dental_faq.csv
├── README.md
└── .gitignore
```

---

## 📋 Requirements

- Python 3.10 or above
- Google Gemini API Key

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/<YOUR_GITHUB_USERNAME>/DentalAI.git
cd DentalAI
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Create a `.env` file

```env
GOOGLE_API_KEY=YOUR_API_KEY
```

### 4. Build the FAISS vector database

```bash
python src/create_vector_db.py
```

### 5. Run the application

```bash
streamlit run app.py
```

---

## 💡 How It Works

1. User asks a dental question or uploads an OPG dental X-ray.
2. The system retrieves relevant information from the FAISS knowledge base.
3. Google Gemini generates an accurate, patient-friendly response.
4. For uploaded X-rays, Gemini Vision analyzes the image and provides possible findings and recommendations.

---

## 📊 Dataset

The project uses a curated collection of dental FAQs and educational resources to build a FAISS vector database for Retrieval-Augmented Generation (RAG).

---

## ⚠️ Disclaimer

This application is intended **for educational purposes only** and does **not** replace professional dental advice, diagnosis, or treatment. Always consult a licensed dentist for medical concerns.

---

## ⭐ Support

If you found this project useful, consider giving it a ⭐ on GitHub.