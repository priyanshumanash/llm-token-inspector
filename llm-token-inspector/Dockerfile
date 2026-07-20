FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY *.py ./
COPY README.md ./

# Warm the tiktoken vocab at build time so the container runs offline.
RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base').encode('warmup')" || \
    echo "warning: tiktoken vocab not cached; will use approximate fallback"

ENTRYPOINT ["python", "inspect_prompt.py"]
CMD ["--no-color"]
