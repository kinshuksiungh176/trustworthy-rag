FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir numpy scikit-learn rank_bm25 beautifulsoup4 pypdf pydantic fastapi uvicorn requests python-dotenv anthropic openai
COPY . .
EXPOSE 8000
# Build the index at startup if needed, then serve the API.
CMD ["sh", "-c", "[ -f data/index/chunks.jsonl ] || python -m scripts.build_index; uvicorn api:app --host 0.0.0.0 --port 8000"]
