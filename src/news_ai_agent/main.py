from pathlib import Path
from fastapi import FastAPI, Request, HTTPException, Header
from fastapi.responses import FileResponse, JSONResponse
from slowapi import Limiter 
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded 
from langsmith import traceable
from dotenv import load_dotenv
from news_ai_agent.monitoring import get_logger, MetricsCollector, RequestTimer
from news_ai_agent.config import get_settings
from news_ai_agent.model import ChatRequest, ChatResponse
from news_ai_agent.agent import AgentService
from news_ai_agent.ingest import ingest as ingest_documents
from news_ai_agent.refresh_data import refresh_data, reset_data
from news_ai_agent.sources import collect_news
from contextlib import asynccontextmanager
import uvicorn
load_dotenv()
settings = get_settings()
metrics: MetricsCollector = None
agent: AgentService = None
logger = get_logger()
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize all component on startup, clean up and shutdonw
    """
    global metrics, agent
    logger.info("Starting production API...",extra={"extra_data":{
        "enviroment" : settings.app_env,
        "model_name" : settings.model_name,
        "tracing_enabled" : settings.langsmith_tracing
    }})
    agent = AgentService()
    metrics = MetricsCollector()
    logger.info("All components initalized. Ready to serve requests.")
    
    yield
    
    logger.info("Shutting down...")

limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title= "News AI Not Agent",
    description="A production-ready chat api with news collector",
    version="1.0.0",
    lifespan=lifespan
)


def main() -> None:
    """Run the API when invoked through the project script."""
    uvicorn.run("news_ai_agent.main:app", host="0.0.0.0", port=8000)

@app.get("/", include_in_schema=False)
async def frontend() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")

app.state.limiter = limiter


def _require_api_key(request: Request) -> None:
    expected = settings.internal_api_key
    if expected and request.headers.get("x-api-key") != expected:
        raise HTTPException(status_code=401, detail="Invalid API key")

async def reate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """Handle rate limit exceed errors"""
    
    logger.warning("Rate limit exceeded", extra = {
        "extra_data":{
            "client_ip": get_remote_address(request),
            "path": request.url.path,
            "method": request.method
        }
    })
    return JSONResponse(
        status_code=429,
        content={
            "error" : "rate_limit_exceeded",
            "message" : "Too many requests, Please try again later.",
            "path": request.url.path,
        },
        headers={"Retry-After" : "60"}
    )
app.add_exception_handler(RateLimitExceeded, reate_limit_handler)

@app.post("/chat", response_model=ChatResponse)
@limiter.limit(settings.rate_limit)
@traceable(name="chat_endpoint")
async def chat(request: Request, body: ChatRequest):
    with RequestTimer() as timer:
        try: 
            result = agent.invoke(body.message)
        except Exception as e:
            logger.error(f"Agent invocation failed: {e}", extra={"extra_data":{
                "thread_id": body.thread_id,
                "error": str(e)
            }})
            raise HTTPException(status_code=500, detail="Agent invocation failed") from e
    timeout = round(timer.elapsed_ms)
    
    logger.info("Request complete", extra = {"extra_data":{
        "thread_id" : body.thread_id,
        "model_used" : settings.model_name,
        "lantency_ms" : timeout}})
    
    chatresponse = ChatResponse(
        response= result.get("response"),

        thread_id = body.thread_id,

        model_used = settings.model_name,

        cached = False,

        processing_time_ms = timeout)
    
    metrics.record_request(
        latency_ms=timeout,
        
        input_tokens= result["input_tokens"],
        
        output_tokens=result["output_tokens"],
        
        cache_hit=False)
    
    return chatresponse


@app.get("/health")
async def health() -> JSONResponse:
    """Report whether the API startup lifecycle has completed."""
    if agent is None or metrics is None:
        return JSONResponse(
            status_code=503,
            content={"status": "starting"},
        )
    return JSONResponse(
        status_code=200,
        content={"status": "ok", "service": "news-ai-agent"},
    )


@app.post("/ingest")
@limiter.limit(settings.rate_limit)
async def ingest(
    request: Request,
    limit: int = settings.num_articles_pre_sources,
    x_api_key: str | None = Header(default=None),
) -> dict[str, int]:
    """Collect, filter, and persist the latest news articles."""
    if settings.internal_api_key and x_api_key != settings.internal_api_key:
        raise HTTPException(status_code=401, detail="Invalid API key")
    if limit < 1 or limit > 1000:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 1000")
    collected, saved, skipped = ingest_documents(limit)
    return {
        "collected": collected,
        "saved": saved,
        "skipped": skipped,
    }


@app.post("/refresh")
@limiter.limit(settings.rate_limit)
async def refresh(request: Request) -> dict[str, int]:
    """Delete expired articles and ingest the latest news."""
    _require_api_key(request)
    return refresh_data()

@app.post("/reset")
@limiter.limit("3/minute")
async def reset(request: Request, confirm: str, x_api_key: str | None = Header(default=None)) -> dict[str, str | int]:
    """Reset all article and vector data after explicit confirmation."""
    if settings.internal_api_key and x_api_key != settings.internal_api_key:
        raise HTTPException(status_code=401, detail="Invalid API key")
    if confirm != "RESET":
        raise HTTPException(
            status_code=400,
            detail="Pass confirm=RESET to reset storage.",
        )
    deleted, collection = reset_data()
    return {"deleted": deleted, "collection": collection}
    
            
