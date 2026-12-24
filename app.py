"""Entrypoint for Hugging Face Spaces (runs FastAPI + built React frontend on port 7860)."""

import uvicorn

try:
    import spaces

    if hasattr(spaces, "gpu"):
        @spaces.gpu
        def _zerogpu_keepalive() -> None:
            return None
except ImportError:
    pass

if __name__ == "__main__":
    uvicorn.run("backend.app:app", host="0.0.0.0", port=7860)
