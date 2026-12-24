"""Entrypoint for Hugging Face Spaces (runs FastAPI + built React frontend on port 7860)."""

import uvicorn
from backend.app import app as fastapi_app

app = fastapi_app

try:
    import gradio as gr
    import spaces

    @spaces.GPU
    def _zerogpu_ping(text: str) -> str:
        return text

    demo = gr.Interface(
        fn=_zerogpu_ping,
        inputs=gr.Textbox(label="Input"),
        outputs=gr.Textbox(label="Output"),
    )
    app = gr.mount_gradio_app(fastapi_app, demo, path="/_gradio")

    # Keep the SPA catch-all route at the very end so /_gradio is reachable.
    catch_all = [r for r in app.router.routes if getattr(r, "path", None) == "/{full_path:path}"]
    other = [r for r in app.router.routes if getattr(r, "path", None) != "/{full_path:path}"]
    app.router.routes = other + catch_all
except ImportError:
    pass

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
