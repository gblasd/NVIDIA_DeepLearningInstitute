import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse, JSONResponse
import httpx
import json
import os
import traceback
from typing import Dict, Any, List, Tuple

# --- Configuration and Defaults ---

DEFAULTS = {
    "TIMEOUT": 60,  # Request timeout in seconds for backend calls
    "URLS": "0.0.0.0:9002,llm_client:9000",  # Backend URLs
    "FILTER_KEYWORDS": "meta,mistral,nvidia,llama-3.2,huggingfacetb",  # Model filter keywords
    "CACHE_REFRESH_INTERVAL": 3600, # Auto-refresh interval in seconds (1 hour)
}

def get_var(key: str) -> str:
    """Fetch a configuration variable, falling back to defaults."""
    return os.getenv(key, DEFAULTS.get(key, ""))

def get_urls() -> List[str]:
    """Parse and normalize backend URLs."""
    # Ensure all URLs start with 'http://' or 'https://'
    return [url if "://" in url else f"http://{url.strip()}" for url in get_var("URLS").split(",")]

def get_filter_keywords() -> List[str]:
    """Parse filter keywords for model filtering."""
    return [kw.strip().lower() for kw in get_var("FILTER_KEYWORDS").split(",")]

# --- Utilities for Model Discovery ---

async def fetch_models_from_server(server_url: str) -> Dict[str, Any]:
    """Fetch available models from a single backend server."""
    timeout_sec = int(get_var("TIMEOUT"))
    try:
        # Use a fresh client for each request
        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            response = await client.get(f"{server_url}/v1/models")
            if response.status_code == 200:
                return {"server": server_url, "models": response.json().get("data", [])}
            return {"error": f"Failed to fetch models from {server_url} (Status: {response.status_code})"}
    except Exception as e:
        # Log error but don't re-raise, discovery should be fault-tolerant
        traceback.print_exc()
        return {"error": f"Exception during model discovery from {server_url}: {type(e).__name__} - {str(e)}"}

async def discover_models_and_cache(app: FastAPI) -> None:
    """Discover models from all backend servers and update the application cache."""
    print("--- Starting model discovery ---")

    tasks = [fetch_models_from_server(server) for server in get_urls()]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    aggregated_models, errors = [], []
    for server, result in zip(get_urls(), results):
        if isinstance(result, dict) and "models" in result:
            # Tag models with their originating server
            for model in result["models"]:
                model["server"] = server
                aggregated_models.append(model)
        elif isinstance(result, dict) and "error" in result:
            errors.append(result["error"])
        else:
            errors.append(f"Unexpected result from {server}: {result}")

    # Apply filtering only to the discovered models
    keywords = get_filter_keywords()
    filtered_models = [
        model for model in aggregated_models 
        if any(kw in model.get("id", "").lower() for kw in keywords)
    ]

    # Update cache
    app.state.models = filtered_models
    app.state.discovery_errors = errors
    print(f"--- Model discovery complete. Found {len(filtered_models)} models. Errors: {len(errors)} ---")

# --- Application Lifecycle and Caching ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown events."""
    print(f"Configured backend servers: {get_urls()}")
    print(f"Model filter keywords: {get_filter_keywords()}")

    # Initialize state
    app.state.models: List[Dict[str, Any]] = []
    app.state.discovery_errors: List[str] = []
    app.state.timeout = int(get_var("TIMEOUT"))

    # Initial model discovery
    await discover_models_and_cache(app)

    # Setup periodic refresh (Optional, but good for dynamic backends)
    # Ref: https://fastapi.tiangolo.com/tutorial/events/
    # loop = asyncio.get_event_loop()
    # app.state.refresh_task = loop.create_task(
    #     periodic_model_refresh(app, int(get_var("CACHE_REFRESH_INTERVAL")))
    # )

    yield # App is running

    # Cleanup on shutdown
    # app.state.refresh_task.cancel() 
    print("Application shutdown complete.")

async def periodic_model_refresh(app: FastAPI, interval: int) -> None:
    """Periodically refresh the model cache."""
    while True:
        await asyncio.sleep(interval)
        print("--- Initiating periodic model cache refresh ---")
        await discover_models_and_cache(app)

# Initialize FastAPI application and apply lifespan
app = FastAPI(lifespan=lifespan)

# --- Endpoints ---

@app.get("/v1/models")
@app.get("/v1/models/")
async def list_models():
    """List all available (and filtered) models from the cache."""
    response = {"object": "list", "data": app.state.models}
    if app.state.discovery_errors:
        response["warnings"] = app.state.discovery_errors
    return JSONResponse(content=response)

@app.get("/v1/models/refresh")
async def refresh_models():
    """Trigger a manual refresh of the model cache."""
    await discover_models_and_cache(app)
    return JSONResponse(content={"status": "Model cache refreshed.", "count": len(app.state.models)})

async def create_completion_base(request: Request, extension: str):
    """Core logic to forward requests to the target LLM server."""
    try:
        # 1. Parse Request
        content = await request.body()
        content_dict = json.loads(content.decode())
        model = content_dict.get("model")
        stream = content_dict.get("stream", False)

        # 2. Find Target Server from Cache
        # Use the cached model list, not a fresh discovery
        model_entry = next((m for m in app.state.models if m["id"] == model), None)
        if not model_entry:
            raise HTTPException(status_code=404, detail=f"Model '{model}' not found in the cache.")
        target_server = model_entry["server"]

        # 3. Prepare Outgoing Request
        # Filter headers to avoid issues with proxying
        headers = {
            key: value for key, value in request.headers.items()
            if key.lower() not in ["host", "content-length", "transfer-encoding"] # content-length will be set by httpx
        }

        call_kws = {
            "url": f"{target_server}/v1/{extension}",
            "headers": headers,
            "data": content
        }

        # 4. Handle Non-Streaming Use Case
        if not stream:
            # Using a fresh httpx client for each request
            async with httpx.AsyncClient(timeout=app.state.timeout) as client:
                try:
                    response = await client.post(**call_kws)
                except httpx.TimeoutException:
                    raise HTTPException(status_code=408, detail="Request timed out from the backend server.")

                # Filter response headers
                filtered_headers = {
                    key: value for key, value in response.headers.items() 
                    if key.lower() not in ["content-length", "content-encoding", "transfer-encoding"]
                }

                return Response(
                    content=response.content, 
                    status_code=response.status_code, 
                    headers=filtered_headers
                )

        # 5. Handle Streaming Use Case
        async def stream_response_generator():
            # Use a fresh httpx client for streaming
            async with httpx.AsyncClient(timeout=app.state.timeout) as client:
                try:
                    # Use client.stream() for chunked/streaming responses
                    async with client.stream("POST", **call_kws) as response:
                        # Check initial status code
                        if response.status_code != 200:
                            # If not 200, read content and raise error (or return a non-stream Response)
                            response_bytes = await response.aread()
                            # Raising HTTPException inside a generator can be tricky, 
                            # so we stop the stream and return a standard Response object from the main function.
                            # We yield the exception details instead of raising.
                            yield {"status_code": response.status_code, "content": response_bytes, "headers": response.headers}
                            return # Stop the generator

                        # Stream the chunks
                        async for chunk in response.aiter_bytes():
                            yield chunk

                except httpx.TimeoutException:
                    raise HTTPException(status_code=408, detail="Streaming request timed out from the backend server.")
                except Exception as e:
                    # Catch connection errors, etc., during streaming
                    print(f"Streaming error: {e}")
                    raise HTTPException(status_code=500, detail=f"Streaming error: {str(e)}")


        # Process the generator
        agen = stream_response_generator()
        first_chunk = await agen.__anext__()

        if isinstance(first_chunk, dict) and "status_code" in first_chunk:
            # Handle non-200 response from the backend
            filtered_headers = {
                key: value for key, value in first_chunk["headers"].items() 
                if key.lower() not in ["content-length", "content-encoding", "transfer-encoding"]
            }
            return Response(
                content=first_chunk["content"], 
                status_code=first_chunk["status_code"], 
                headers=filtered_headers
            )
        else:
            # 200 OK, start the StreamingResponse
            # Re-insert the first chunk before yielding the rest of the generator
            async def re_insert_first_chunk_and_stream(first_chunk, agen):
                yield first_chunk
                async for chunk in agen:
                    yield chunk

            return StreamingResponse(
                re_insert_first_chunk_and_stream(first_chunk, agen), 
                media_type='text/event-stream'
            )

    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON in request body.")
    except HTTPException:
        # Re-raise explicit HTTP exceptions
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"An unexpected error occurred: {str(e)}"
        )


@app.post("/v1/{path:path}")
@app.get("/v1/{path:path}") # Support GET requests if the backend does (e.g., /v1/embeddings endpoint that uses GET)
async def handle_request(request: Request, path: str):
    """Forwards requests based on the path to the appropriate OpenAPI endpoint."""
    return await create_completion_base(request, extension=path)

# --- Health Check ---

@app.get("/health")
async def health_check():
    """Simple health check endpoint."""
    return {"status": "healthy"}
