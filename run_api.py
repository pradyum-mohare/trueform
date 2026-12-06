"""Launch the optional TrueForm FastAPI backend server."""

import uvicorn

if __name__ == "__main__":
    uvicorn.run("trueform.api.server:app", host="127.0.0.1", port=8000, reload=False)
