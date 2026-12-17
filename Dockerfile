FROM python:3.15-slim

# Set working directory
WORKDIR /app

# Install system dependencies (sorted alphanumerically)
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p documents indexes logs temp backups media staticfiles

# Set Django settings module
ENV DJANGO_SETTINGS_MODULE=django_app.settings

# Collect static files (served by WhiteNoise) and create non-root user.
# settings.py refuses to load without DJANGO_SECRET_KEY, so give this one
# build step a throwaway key; the real key is only ever supplied at runtime.
# No "|| true": a collectstatic failure should fail the build.
RUN DJANGO_SECRET_KEY=collectstatic-build-only-not-a-secret python manage.py collectstatic --noinput && \
    useradd -m -u 1000 raguser && \
    chown -R raguser:raguser /app

# Switch to non-root user
USER raguser

# Expose ports
EXPOSE 8000

# Health check for Django
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/api/health/ || exit 1

# Serve with gunicorn, not Django's development server. One worker process
# with threads: conversation history and loaded indexes are cached in process
# memory (rag_app/views.py), so several worker processes would split a user's
# conversation across processes. The views already lock for threaded access.
# The long timeout leaves room for slow LLM/indexing requests.
CMD ["gunicorn", "django_app.wsgi:application", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "8", "--timeout", "120", "--access-logfile", "-"]
