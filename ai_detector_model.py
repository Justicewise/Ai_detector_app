# ai-detector/ai_detector_model.py
from PIL import Image, UnidentifiedImageError
import os
import torch

# ... (your model loading code) ...

def predict_ai_image(image_path):
    try:
        # Validate image
        if not os.path.isfile(image_path):
            return False, 0.5

        # Open with strict validation
        with Image.open(image_path) as img:
            # Convert to RGB (handles RGBA, grayscale, etc.)
            if img.mode != "RGB":
                img = img.convert("RGB")
            # Optional: reject tiny images
            if min(img.size) < 32:
                return False, 0.5

            # Apply transform & predict
            img_t = transform(img).unsqueeze(0).to(_device)
            with torch.no_grad():
                prob = get_model()(img_t).item()

        is_ai = prob > 0.5
        confidence = prob if is_ai else 1 - prob
        return is_ai, min(confidence, 0.999)  # cap at 99.9%

    except (UnidentifiedImageError, OSError, RuntimeError, ValueError) as e:
        print(f"Invalid image file: {e}")
        return False, 0.5
    except Exception as e:
        print(f"Unexpected error: {e}")
        return False, 0.5
