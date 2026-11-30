"""FastAPI application for model inference and experiment results."""

import os
from io import BytesIO
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from backend.predict import load_models, predict


ROOT_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
FRONTEND_DIR = ROOT_DIR / "frontend"
MAX_UPLOAD_SIZE = 5 * 1024 * 1024
ALLOWED_EXTENSIONS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP",
}

app = FastAPI()
_MOCK_MODE = False
_MODELS = load_models(CHECKPOINT_DIR)
if not _MODELS and os.getenv("MOCK") == "1":
    _MOCK_MODE = True
elif not _MODELS:
    raise RuntimeError(
        f"No model checkpoints found in {CHECKPOINT_DIR}. "
        "Set MOCK=1 to run without checkpoints."
    )


@app.get("/models")
def get_models() -> dict[str, list[str]]:
    """List the loaded model run names."""
    names = ["mock_model"] if _MOCK_MODE else sorted(_MODELS)
    return {"models": names}


@app.post("/predict")
async def predict_image(
    file: UploadFile | None = File(default=None),
    model: str | None = Form(default=None),
) -> dict[str, object]:
    """Validate an uploaded image and return its top-five predictions."""
    if file is None:
        raise HTTPException(status_code=400, detail="A multipart file field is required.")
    if not model:
        raise HTTPException(status_code=400, detail="A model name is required.")

    if model not in ({"mock_model"} if _MOCK_MODE else _MODELS):
        raise HTTPException(status_code=400, detail=f"Unknown model: {model!r}.")

    extension = Path(file.filename or "").suffix.lower()
    expected_format = ALLOWED_EXTENSIONS.get(extension)
    if expected_format is None:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image type. Upload a JPG, PNG, or WEBP image.",
        )

    contents = await file.read(MAX_UPLOAD_SIZE + 1)
    if len(contents) > MAX_UPLOAD_SIZE:
        raise HTTPException(status_code=400, detail="Image exceeds the 5 MB size limit.")

    try:
        with Image.open(BytesIO(contents)) as image_file:
            actual_format = image_file.format
            image_file.verify()
        if actual_format != expected_format:
            raise HTTPException(
                status_code=400,
                detail="Image content does not match its filename extension.",
            )
        with Image.open(BytesIO(contents)) as image_file:
            image = image_file.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from error

    if _MOCK_MODE:
        predictions = [
            {"label": "cat", "prob": 0.7},
            {"label": "dog", "prob": 0.3},
        ]
    else:
        try:
            predictions = predict(image, model, topk=5)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    return {"model": model, "predictions": predictions}


@app.get("/results")
def get_results() -> list[dict[str, object]]:
    """Return comparison.csv as a JSON list of result records."""
    comparison_path = RESULTS_DIR / "comparison.csv"
    if not comparison_path.is_file():
        raise HTTPException(status_code=404, detail="Comparison results are not available.")
    return pd.read_csv(comparison_path).to_dict(orient="records")


@app.get("/results/per_class/{run}")
def get_per_class_results(run: str) -> dict[str, object]:
    """Return per-class F1 scores for a loaded model run."""
    if run not in _MODELS:
        raise HTTPException(status_code=404, detail=f"Unknown model run: {run!r}.")

    per_class_path = RESULTS_DIR / "per_class" / f"{run}_per_class.csv"
    if not per_class_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Per-class results are not available for {run!r}.",
        )

    per_class = pd.read_csv(per_class_path)
    if not {"class_name", "f1"}.issubset(per_class.columns):
        raise HTTPException(
            status_code=500,
            detail=f"Per-class results for {run!r} have an invalid format.",
        )
    return {
        "run": run,
        "per_class": per_class[["class_name", "f1"]].to_dict(orient="records"),
    }


app.mount(
    "/",
    StaticFiles(directory=str(FRONTEND_DIR), html=True, check_dir=False),
    name="frontend",
)
