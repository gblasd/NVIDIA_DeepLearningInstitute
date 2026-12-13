import asyncio
import logging
import os
import random
import traceback
import uuid
from contextlib import asynccontextmanager
from time import time
from typing import Optional

import aiohttp
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from diffusers import DiffusionPipeline

#########################################################################################
## Configuration and Logging Setup; global settings and checks
#########################################################################################
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("TextToImageService")
MODEL_PATH = os.getenv("MODEL_PATH", "stabilityai/stable-diffusion-xl-base-1.0")
IMAGE_DIR = os.path.join("/dli/task/generated_images")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

#########################################################################################
## FastAPI Application Setup
#########################################################################################
app = FastAPI()  # Initialize FastAPI app
globals = {      # Shared global resources
    "pipeline": None,
}

#########################################################################################
## Lifespan Context Manager: Dictates what all happens to construct and tear down server
#########################################################################################

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages application lifespan:
    - Initializes shared resources (e.g., HTTP client, model pipeline).
    - Cleans up resources on shutdown.
    """
    if DEVICE != "cuda":
        raise RuntimeError("CUDA device is required for this application.")
    os.makedirs(IMAGE_DIR, exist_ok=True)  # Ensure image directory exists
    session = aiohttp.ClientSession()
    try:
        logger.info("Loading model on CUDA...")
        globals["pipeline"] = DiffusionPipeline.from_pretrained(
            MODEL_PATH, torch_dtype=torch.float16, use_safetensors=True, variant="fp16",
        ).to(DEVICE)
        globals["pipeline"].enable_xformers_memory_efficient_attention()
        # Perform a warm-up operation to force memory allocation
        dummy_prompt = "A blank test image" 
        generator = torch.Generator(device=DEVICE).manual_seed(0)
        _ = globals["pipeline"](dummy_prompt, num_inference_steps=1, generator=generator)
        ## Announce server is ready, list basic route info
        logger.info("Server Ready. Routes:")
        [logger.info(f" - {r} ({getattr(r, 'description', '')})") for r in app.routes]
        yield  ## Yields scope to allow server to run. On shutdown, will get scope back
    finally:
        await session.close()
        logger.warning("Application shutdown complete.")

app.router.lifespan_context = lifespan

#########################################################################################
## API Endpoints. These functions can be called from any user with access to server port
#########################################################################################

@app.get("/")
@app.post("/")
@app.options("/")
async def base():
    """Root endpoint for a simple health check or welcome message."""
    return {"message": "Welcome to Diffusers! Use this service to generate images from prompts."}

class TextToImageInput(BaseModel):
    """Schema for image generation input."""
    model: str
    prompt: str
    size: Optional[str] = None
    n: Optional[int] = None

@app.post("/v1/images/generations")
async def generate_image(image_input: TextToImageInput):
    """Endpoint to generate an image from a given prompt using the shared diffusion pipeline."""
    try:
        logger.info(f"[Request] {image_input}")
        if globals["pipeline"] is None:
            raise HTTPException(status_code=500, detail="Model pipeline is not initialized")
        generator = torch.Generator(device=DEVICE)
        generator.manual_seed(random.randint(0, 10000000))
        # Run pipeline in a thread pool to avoid blocking the event loop
        loop = asyncio.get_event_loop()
        pipe_kws = {**image_input.__dict__, "generator": generator}
        pipe_kws["num_images_per_prompt"] = pipe_kws.get("n") or 1
        start_time = time()
        output = await loop.run_in_executor(None, lambda: globals["pipeline"](**pipe_kws))
        end_time = time() - start_time
        image_urls = [save_image(img) for img in output.images]
        logger.info(f" - Generated {image_urls} over {end_time:.4f}s")
        return {"data": [{"url": url} for url in image_urls]}
    except Exception as e:
        logger.error(f"Error during image generation: {str(e)}")
        trace = f"{str(e)}\n{traceback.format_exc()}"
        raise HTTPException(status_code=500, detail=f"Image generation failed: {trace}")

def save_image(image) -> str:
    """Saves the generated image to the designated directory and returns its public URL."""
    filename = f"draw_{uuid.uuid4().hex[:8]}.png"
    image_path = os.path.join(IMAGE_DIR, filename)
    logger.info(f"Saving image to {image_path}")
    image.save(image_path)
    return image_path

#########################################################################################
## Standalone Execution for Local Development
#########################################################################################

if __name__ == "__main__":
    logger.info("Starting application...")
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
