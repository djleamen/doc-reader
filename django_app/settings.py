"""
Django settings for django_app project.
"""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Build paths inside the project like this: BASE_DIR / 'subdir'.
BASE_DIR = Path(__file__).resolve().parent.parent

# Quick-start development settings - unsuitable for production
# See https://docs.djangoproject.com/en/4.2/howto/deployment/checklist/

# SECURITY WARNING: don't run with debug turned on in production!
DEBUG = os.getenv('DEBUG', 'False').lower() == 'true'

SECRET_KEY = os.getenv('DJANGO_SECRET_KEY')
if not SECRET_KEY:
    raise ValueError("DJANGO_SECRET_KEY environment variable must be set in production")

ALLOWED_HOSTS = os.getenv('ALLOWED_HOSTS', 'localhost,127.0.0.1').split(',') + ['testserver']

# Application definition
INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'rest_framework',
    'corsheaders',
    'rag_app',
]

MIDDLEWARE = [
    'corsheaders.middleware.CorsMiddleware',
    'django.middleware.security.SecurityMiddleware',
    # Serves STATIC_ROOT (filled by collectstatic) when DEBUG is off, where
    # Django itself serves no static files.
    'whitenoise.middleware.WhiteNoiseMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

ROOT_URLCONF = 'django_app.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [BASE_DIR / 'templates'],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
            ],
        },
    },
]

WSGI_APPLICATION = 'django_app.wsgi.application'

# Database
# https://docs.djangoproject.com/en/4.2/ref/settings/#databases
DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        # SQLITE_PATH lets containers keep the database on a shared volume.
        'NAME': os.getenv('SQLITE_PATH', str(BASE_DIR / 'db.sqlite3')),
    }
}

# Password validation
# https://docs.djangoproject.com/en/4.2/ref/settings/#auth-password-validators
AUTH_PASSWORD_VALIDATORS = [
    {
        'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator',
    },
    {
        'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator',
    },
    {
        'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator',
    },
    {
        'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator',
    },
]

# Internationalization
# https://docs.djangoproject.com/en/4.2/topics/i18n/
LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'UTC'
USE_I18N = True
USE_TZ = True

# Static files (CSS, JavaScript, Images)
# https://docs.djangoproject.com/en/4.2/howto/static-files/
STATIC_URL = '/static/'
STATIC_ROOT = BASE_DIR / 'staticfiles'

# Only include static directory if it exists
STATICFILES_DIRS = []
if (BASE_DIR / 'static').exists():
    STATICFILES_DIRS.append(BASE_DIR / 'static')

# Media files
MEDIA_URL = '/media/'
MEDIA_ROOT = BASE_DIR / 'media'

# Default primary key field type
# https://docs.djangoproject.com/en/4.2/ref/settings/#default-auto-field
DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# Authentication
LOGIN_URL = 'login'
LOGIN_REDIRECT_URL = 'home'
LOGOUT_REDIRECT_URL = 'login'

# REST Framework settings
REST_FRAMEWORK = {
    'DEFAULT_PAGINATION_CLASS': 'rest_framework.pagination.PageNumberPagination',
    'PAGE_SIZE': 20,
    # All API endpoints require an authenticated session by default.
    # Set REQUIRE_API_AUTH=False in .env to disable authentication for local
    # development only. Individual views may override this with permission_classes.
    'DEFAULT_PERMISSION_CLASSES': [
        'rest_framework.permissions.AllowAny'
        if os.getenv('REQUIRE_API_AUTH', 'True').lower() == 'false'
        else 'rest_framework.permissions.IsAuthenticated',
    ],
    # Enable CSRF protection for session authentication
    'DEFAULT_AUTHENTICATION_CLASSES': [
        'rest_framework.authentication.SessionAuthentication',
    ],
}

# CORS settings
CORS_ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]

# Allow additional origins to be supplied via environment (comma-separated).
_extra_cors_origins = os.getenv('CORS_ALLOWED_ORIGINS', '').strip()
if _extra_cors_origins:
    CORS_ALLOWED_ORIGINS += [
        origin.strip() for origin in _extra_cors_origins.split(',') if origin.strip()
    ]

# Never reflect arbitrary origins by default, even when DEBUG is on. Opt in
# explicitly with CORS_ALLOW_ALL_ORIGINS=True for throwaway local testing only.
CORS_ALLOW_ALL_ORIGINS = os.getenv('CORS_ALLOW_ALL_ORIGINS', 'False').lower() == 'true'

# RAG Engine settings (from existing .env)
RAG_SETTINGS = {
    'OPENAI_API_KEY': os.getenv('OPENAI_API_KEY'),
    'EMBEDDING_MODEL': os.getenv('EMBEDDING_MODEL', 'text-embedding-ada-002'),
    'CHAT_MODEL': os.getenv('CHAT_MODEL', 'gpt-4o'),
    'MAX_TOKENS': int(os.getenv('MAX_TOKENS', '4000')),
    'TEMPERATURE': float(os.getenv('TEMPERATURE', '0.1')),
    'VECTOR_DB_TYPE': os.getenv('VECTOR_DB_TYPE', 'faiss'),
    'CHUNK_SIZE': int(os.getenv('CHUNK_SIZE', '1000')),
    'CHUNK_OVERLAP': int(os.getenv('CHUNK_OVERLAP', '200')),
    'TOP_K_RESULTS': int(os.getenv('TOP_K_RESULTS', '5')),
    'MAX_DOCUMENT_SIZE_MB': int(os.getenv('MAX_DOCUMENT_SIZE_MB', '100')),
    'SUPPORTED_FORMATS': os.getenv('SUPPORTED_FORMATS', 'pdf,docx,txt,md').split(','),
}

# File upload settings
FILE_UPLOAD_MAX_MEMORY_SIZE = RAG_SETTINGS['MAX_DOCUMENT_SIZE_MB'] * 1024 * 1024  # MB to bytes
DATA_UPLOAD_MAX_MEMORY_SIZE = FILE_UPLOAD_MAX_MEMORY_SIZE

# Directory settings
DOCUMENTS_DIR = BASE_DIR / 'documents'
INDEXES_DIR = BASE_DIR / 'indexes'
LOGS_DIR = BASE_DIR / 'logs'

# Create directories if they don't exist
os.makedirs(DOCUMENTS_DIR, exist_ok=True)
os.makedirs(INDEXES_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

# Security Settings
# These settings help protect against various attacks including SQL injection

# Security headers
SECURE_BROWSER_XSS_FILTER = True
SECURE_CONTENT_TYPE_NOSNIFF = True
X_FRAME_OPTIONS = 'DENY'

# HTTPS-only hardening. On by default whenever DEBUG is off (but not during
# testing). Set SECURE_SSL_REDIRECT=False to serve plain http://localhost with
# DEBUG off, e.g. `python main.py start` or Docker Compose on your machine:
# Django's development server cannot speak HTTPS, so redirecting to it breaks
# every page.
_https_only_default = 'false' if DEBUG else 'true'
_https_only = (os.getenv('SECURE_SSL_REDIRECT') or _https_only_default).lower() == 'true'
if _https_only and 'test' not in sys.argv:
    SECURE_SSL_REDIRECT = True
    # Health checks from load balancers and container runtimes usually use
    # plain HTTP; a redirect would hide whether the app is actually up.
    SECURE_REDIRECT_EXEMPT = [r'^api/health/$', r'^api/azure/health/$']
    SECURE_HSTS_SECONDS = 31536000  # 1 year
    SECURE_HSTS_INCLUDE_SUBDOMAINS = True
    SECURE_HSTS_PRELOAD = True
    SESSION_COOKIE_SECURE = True
    CSRF_COOKIE_SECURE = True

# Additional security settings for SQL injection prevention
# These help prevent various forms of injection attacks
SECURE_REFERRER_POLICY = 'strict-origin-when-cross-origin'

# Database connection security
# SQLite doesn't need the MySQL-specific init_command
if DATABASES['default']['ENGINE'] == 'django.db.backends.mysql':
    DATABASES['default']['OPTIONS'] = {
        # Prevent unsafe SQL operations for MySQL
        'init_command': "SET sql_mode='STRICT_TRANS_TABLES'",
    }

# Logging configuration for security monitoring
LOGGING = {
    'version': 1,
    'disable_existing_loggers': False,
    'handlers': {
        'security_file': {
            'level': 'WARNING',
            'class': 'logging.FileHandler',
            'filename': LOGS_DIR / 'security.log',
            'formatter': 'verbose',
        },
        'django_file': {
            'level': 'ERROR',
            'class': 'logging.FileHandler',
            'filename': LOGS_DIR / 'django.log',
            'formatter': 'verbose',
        },
    },
    'formatters': {
        'verbose': {
            'format': '{levelname} {asctime} {module} {process:d} {thread:d} {message}',
            'style': '{',
        },
    },
    'loggers': {
        'django.security': {
            'handlers': ['security_file'],
            'level': 'WARNING',
            'propagate': True,
        },
        'django': {
            'handlers': ['django_file'],
            'level': 'ERROR',
            'propagate': True,
        },
    },
}
