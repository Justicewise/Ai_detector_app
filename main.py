# ai-detector/main.py
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os

# Create FastAPI app
app = FastAPI()

# Enable CORS (so your frontend can talk to this backend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins (OK for testing)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Simulated AI detection function (no real model needed)
def predict_ai_image(filename: str):
    """
    Simulates AI detection based on filename.
    In real use, this would run a neural network.
    """
    filename_lower = filename.lower()
    # If filename suggests it's AI, return AI
    if any(word in filename_lower for word in ["ai", "fake", "midjourney", "dalle", "stable", "generated"]):
        return True, 0.87
    else:
        return False, 0.92

@app.post("/detect")
async def detect_ai(file: UploadFile = File(...)):
    # Only allow images
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="File must be an image (JPEG or PNG).")

    # Limit file size (10 MB)
    file_content = await file.read()
    if len(file_content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large. Max size: 10 MB.")

    # Simulate detection using filename
    is_ai, confidence = predict_ai_image(file.filename)

    return JSONResponse({
        "is_ai_generated": is_ai,
        "confidence": confidence,
        "filename": file.filename
    })

# For local testing
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
