"""Entry point: loads .env, then starts the API and web UI on port 8000."""
import os
import sys

from dotenv import load_dotenv

# Load .env before importing anything that reads environment variables.
load_dotenv()

import uvicorn  # noqa: E402

if __name__ == "__main__":
    if not os.getenv("GOOGLE_API_KEY"):
        sys.exit("GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key.")
    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, log_level="info")
