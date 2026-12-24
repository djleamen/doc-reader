"""
Main entry point for the RAG Document Q&A system.
This is the unified entry point for all system operations.

Written by DJ Leamen (2025-2026)
"""

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Constants
MANAGE_PY = 'manage.py'


def main():
    '''
    Main entry point for the RAG Document Q&A system.
    Parses command-line arguments and dispatches to appropriate
    functionality: quick start, Django app, CLI, or setup.
    '''
    parser = argparse.ArgumentParser(
        description="RAG Document Q&A System - Unified Entry Point",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py start                  # Quick start with setup
  python main.py django                 # Start Django web app
  python main.py cli add doc.pdf        # Add document via CLI
  python main.py cli query "question"   # Query via CLI
  python main.py setup                  # First-time setup only
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Start command (recommended for most users)
    start_parser = subparsers.add_parser("start", help="Quick start with automatic setup")
    start_parser.add_argument("--host", default="127.0.0.1", help="Host to bind to")
    start_parser.add_argument("--port", type=int, default=8000, help="Port to bind to")

    # Django command
    django_parser = subparsers.add_parser("django", help="Start Django web application (setup required)")
    django_parser.add_argument("--host", default="127.0.0.1", help="Host to bind to")
    django_parser.add_argument("--port", type=int, default=8000, help="Port to bind to")

    # CLI command
    subparsers.add_parser("cli", help="Use the CLI interface")

    # Setup command (first time only)
    subparsers.add_parser("setup", help="First-time environment setup")

    # Hand everything after "cli" to the CLI's own parser. Parsing it here would
    # reject the CLI's options (--conversational, --index-name, ...).
    if sys.argv[1:2] == ["cli"]:
        from src.cli import main as cli_main
        sys.argv = ["main.py cli"] + sys.argv[2:]
        cli_main()
        return

    args = parser.parse_args()

    if not args.command:
        # Default to start command if no args given
        args.command = "start"
        args.host = "127.0.0.1"
        args.port = 8000

    if args.command == "start":
        # Quick start with automatic setup
        print("RAG Document Q&A System - Quick Start")
        print("This will set up and start the system automatically.")

        # Check if setup is needed
        if not Path(".env").exists() or not Path("venv").exists():
            print("First time setup required...")
            run_setup()

        # Setup installs the dependencies into venv, so continue there if this
        # interpreter does not have them.
        if importlib.util.find_spec("django") is None and not os.getenv("RAG_IN_VENV"):
            venv_python = Path("venv", "Scripts" if os.name == "nt" else "bin", "python")
            sys.exit(subprocess.call(
                [str(venv_python), *sys.argv], env={**os.environ, "RAG_IN_VENV": "1"}))

        # Start Django with setup
        start_django(args.host, args.port, with_setup=True)

    elif args.command == "django":
        # Direct Django start (assumes setup is done)
        start_django(args.host, args.port, with_setup=False)

    elif args.command == "setup":
        run_setup()


def run_setup():
    '''
    Run first-time setup script.
    Executes setup.py and handles errors gracefully.
    '''
    print("Running first-time setup...")
    try:
        # First try without capturing output to see what happens
        subprocess.run([sys.executable, "setup.py"], check=True)
        print("Setup completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"Setup failed with exit code {e.returncode}")
        # Try again with captured output to get error details
        try:
            result = subprocess.run([sys.executable, "setup.py"], capture_output=True, text=True, check=False)
            if result.stdout:
                print(f"Output: {result.stdout}")
            if result.stderr:
                print(f"Error: {result.stderr}")
        except Exception:
            pass
        sys.exit(1)
    except Exception as e:
        print(f"Setup failed with unexpected error: {e}")
        sys.exit(1)


def start_django(host="127.0.0.1", port=8000, with_setup=False):
    '''
    Start the Django development server.
    
    :param host: Host address to bind the server
    :param port: Port number to bind the server
    :param with_setup: Whether to run migrations and collectstatic before starting
    '''
    import django
    from django.core.management import execute_from_command_line

    # Set Django settings module
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'django_app.settings')

    try:
        django.setup()
    except Exception as django_error:
        print(f"Django setup failed: {django_error}")
        print("Try running: python main.py setup")
        sys.exit(1)

    if with_setup:
        print("Running Django migrations and collecting static files...")
        try:
            # Only apply the committed migrations. makemigrations here would
            # write new migration files into the user's checkout whenever the
            # installed Django version or a local edit changes model state.
            execute_from_command_line([MANAGE_PY, 'migrate'])
            execute_from_command_line([MANAGE_PY, 'collectstatic', '--noinput'])
        except Exception as setup_error:
            print(f"Setup warning: {setup_error}")

    # Start Django development server
    print(f"Starting Django server at http://{host}:{port}")
    print("Press Ctrl+C to stop the server")
    try:
        execute_from_command_line([
            MANAGE_PY, 'runserver', f'{host}:{port}'
        ])
    except KeyboardInterrupt:
        print("\nServer stopped")
    except Exception as server_error:
        print(f"Server error: {server_error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
