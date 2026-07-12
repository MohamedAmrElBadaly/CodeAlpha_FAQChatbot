# CodeAlpha AI FAQ Assistant

A semantic FAQ chatbot developed for the CodeAlpha Artificial Intelligence Internship.

## Overview

The application answers questions related to Artificial Intelligence, Machine Learning, Python, NLP, Computer Vision, Deep Learning, and model evaluation.

It uses Sentence Transformer embeddings and cosine similarity to understand the meaning of a user's question and retrieve the most relevant answer.

## Main Features

- Modern Streamlit chat interface
- More than 90 curated FAQ entries
- NLP text preprocessing
- Sentence Transformer semantic embeddings
- Cached FAQ embeddings for faster responses
- TF-IDF and cosine similarity fallback
- Confidence threshold to prevent unreliable answers
- Special handling for greetings and thank-you messages
- Quick-question buttons
- Chat history
- Clear conversation button
- Downloadable FAQ dataset
- Responsive sidebar with project information

## Technologies

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Sentence Transformers
- PyTorch
- TF-IDF
- Cosine Similarity

## Project Structure

```text
CodeAlpha_FAQChatbot_V2/
├── app.py
├── faq_data.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

```bash
pip install -r requirements.txt
```

## Run

```bash
python -m streamlit run app.py
```

The Sentence Transformer model may be downloaded during the first run. If it cannot be loaded, the app automatically switches to TF-IDF and cosine similarity.

## Example Questions

- What is artificial intelligence?
- What is the difference between precision and recall?
- How can overfitting be reduced?
- Why is Python used in AI?
- Explain RAG.
- What is object detection?
- Can this chatbot be used for another topic?

## CodeAlpha Requirements Covered

- FAQ question and answer dataset
- NLP preprocessing
- Similarity and intent-based matching
- Best-answer retrieval
- Interactive chatbot interface

## Developer

Mohamed Amr Elbadaly