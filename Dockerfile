# CascadeETA - Production Hugging Face Spaces Dockerfile
# Authored and engineered by Manish Kumar Desireddi
FROM python:3.12-slim

# Install system runtime libraries (libgomp1 is required by LightGBM for OpenMP)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set environment variables for production container execution
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=7860 \
    HOST=0.0.0.0

# Create standard Hugging Face non-root user with UID 1000
RUN useradd -m -u 1000 user

WORKDIR /app

# Install Python package dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy repository source code and assets
COPY . .

# Ensure non-root user owns /app so DuckDB runtime inserts and write locks succeed
RUN chown -R user:user /app

# Switch to non-root user
USER user

# Expose Hugging Face Spaces port
EXPOSE 7860

# Launch FastAPI simulation backend
CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "7860"]