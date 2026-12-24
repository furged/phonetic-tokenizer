# Stage 1: Build React/Vite frontend
FROM node:22-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: FastAPI + Epitran + Static Frontend (port 7860 for Hugging Face Spaces)
FROM python:3.12-slim
WORKDIR /app

RUN pip install --no-cache-dir -r /dev/stdin <<'EOF'
fastapi>=0.115
uvicorn>=0.30
epitran>=1.25
panphon>=0.20
tokenizers>=0.19
EOF

COPY backend/ ./backend/
COPY results/normalization_95pct.csv ./results/normalization_95pct.csv
COPY results/tokenizers/ ./results/tokenizers/
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

EXPOSE 7860
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "7860"]
