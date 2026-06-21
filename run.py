import sys
import os

# Load .env FIRST before any other imports
from dotenv import load_dotenv
load_dotenv(override=True)

# Verify key loaded (debug - remove after fix)
key = os.getenv("GOOGLE_API_KEY", "NOT FOUND")
print(f"[DEBUG] GOOGLE_API_KEY loaded: {key[:8]}..." if key != "NOT FOUND" else "[DEBUG] GOOGLE_API_KEY NOT FOUND!")

sys.path.insert(0, os.path.dirname(__file__))

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,   # <-- set to False so env vars don't get lost on reload
        log_level="info",
    )