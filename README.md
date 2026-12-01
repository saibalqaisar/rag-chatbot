# RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions from your own documents. It splits your files into chunks, finds the most relevant ones for each question, and passes them to an LLM so answers stay grounded in your data.

## How it works

1. **Load**: reads `.txt` and `.md` files from the `docs/` folder
2. **Chunk**: splits text into overlapping pieces
3. **Embed**: converts chunks to vectors with `sentence-transformers`
4. **Retrieve**: finds the top-k chunks most similar to the question (cosine similarity)
5. **Generate**: sends the question plus retrieved context to Claude and prints the answer

## Setup

```bash
git clone https://github.com/saibalqaisar/rag-chatbot.git
cd rag-chatbot
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your API key:

```
ANTHROPIC_API_KEY=your_key_here
```

## Usage

1. Put your documents in a `docs/` folder
2. Run the chatbot:

```bash
python app.py
```

3. Ask questions. Type `exit` to quit.

## Project structure

```
rag-chatbot/
├── app.py
├── requirements.txt
├── .env.example
├── docs/
└── README.md
```

## Roadmap

- [ ] PDF support
- [ ] Persistent vector store (FAISS / Chroma)
- [ ] Web UI (Streamlit)
- [ ] Source citations in answers

## License

MIT
