almindhar_kb_assistant/
├── main.py
├── requirements.txt
├── src/
│   ├── ingest.py
│   ├── retrieval.py
│   ├── query.py
│   └── __init__.py
├── data/
│   ├── Tech_Sheet_FAFS4272LW0.pdf
│   ├── Tech_Sheet_FASE7073NW.pdf
│   ├── Tech_Sheet_FFLE3900UW.pdf
│   └── Tech_Sheet_FFQE5000QW.pdf
├── index/
│   ├── chunks.jsonl
│   ├── kb.json
│   ├── tests.json
│   └── tfidf.joblib


Setup Instructions (Windows)
1. Create and activate a virtual environment

From the project root directory:

python -m venv .venv
.\.venv\Scripts\activate



2. Install dependencies
pip install -r requirements.txt


3. Ingest PDFs and Build the Index

This command parses all PDF manuals in the data/ directory, extracts structured text chunks, builds a TF-IDF retrieval index, and generates the artifacts used during querying.

python main.py ingest --data-dir data --out-dir index