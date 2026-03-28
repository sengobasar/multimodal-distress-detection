from __future__ import annotations

import sys
import csv
import json
import logging
import time
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, status, UploadFile, File, Form, Depends, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

# Configure general logging for application startup/errors not tied to a session
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

# ------------------------------------------------------------
# Path setup
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = BASE_DIR / "uploads"
LOGS_DIR = BASE_DIR / "logs"

DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

SESSIONS_JSON = DATA_DIR / "sessions.json"
SESSIONS_CSV = DATA_DIR / "sessions.csv"

logger.info("Backend starting...")
logger.info(f"Backend path: {BASE_DIR}")

# ------------------------------------------------------------
# ML Engine
# ------------------------------------------------------------

from mental_state_engine.src.main import run_pipeline
from face_affect_pipeline.affect_runner import run_affect_pipeline
from utils.session_logger import SessionLogger

from baseline_model import (
    update_baseline,
    compute_z_score,
    load_baseline,
)

# RAG-CBT Module
from rag_cbt.rag_service import RagService
from rag_cbt.therapy_graph import TherapyGraph

# ------------------------------------------------------------
# Pydantic Models
# ------------------------------------------------------------


class SafetyFlagIn(BaseModel):
    code: str
    label: str
    triggered_by: str
    rating: int
    severity: str


class ModuleScoreIn(BaseModel):
    module: str
    total_score: int
    question_count: int
    average_score: float
    max_possible: int
    severity: str


class ResponseIn(BaseModel):
    question_id: str
    module: str
    question_text: str
    rating: int = Field(..., ge=1, le=5)
    answered_at: str


class SessionIn(BaseModel):

    session_id: str
    started_at: str
    completed_at: Optional[str] = None
    app_version: str = "1.0.0"

    total_questions_answered: int
    is_high_risk: bool

    user_text: Optional[str] = None

    safety_flags: List[SafetyFlagIn] = Field(default_factory=list)
    module_scores: Dict[str, ModuleScoreIn] = Field(default_factory=dict)
    responses: List[ResponseIn] = Field(default_factory=list)

    @field_validator("session_id")
    @classmethod
    def validate_uuid(cls, v: str) -> str:
        import uuid
        uuid.UUID(v)
        return v


# ------------------------------------------------------------
# FastAPI App
# ------------------------------------------------------------

app = FastAPI(title="Multimodal Mental Health API")

# Initialize RAG Services
rag_service = RagService()
therapy_graph = TherapyGraph()

from fastapi.staticfiles import StaticFiles

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files (graphs and uploads)
GRAPHS_DIR = BASE_DIR / "graphs"
GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/graphs", StaticFiles(directory=str(GRAPHS_DIR)), name="graphs")
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")

from fastapi.responses import JSONResponse
import traceback
from fastapi.exceptions import RequestValidationError

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    logger.error(f"VALIDATION ERROR: {exc.errors()}", exc_info=True)
    return JSONResponse(
        status_code=422,
        content={"status": "error", "message": "Validation Error", "details": exc.errors()}
    )

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    trace = traceback.format_exc()
    logger.error(f"GLOBAL ERROR: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"status": "error", "message": str(exc), "trace": trace}
    )

# ------------------------------------------------------------
# Storage Helpers
# ------------------------------------------------------------


def _append_json(data: dict):

    data["received_at"] = datetime.utcnow().isoformat()

    with open(SESSIONS_JSON, "a", encoding="utf-8") as f:
        f.write(json.dumps(data) + "\n")

def _append_csv(session: SessionIn, risk_score: float, risk_level: str):

    # Calculate total questions from modules if total_questions_answered is 0
    total_q = session.total_questions_answered
    if total_q == 0 and session.module_scores:
        total_q = sum(m.question_count for m in session.module_scores.values())

    row: Dict[str, Any] = {
        "session_id": session.session_id,
        "started_at": session.started_at,
        "completed_at": session.completed_at or "",
        "total_questions": total_q,
        "risk_score": f"{risk_score:.4f}",
        "risk_level": risk_level,
        "is_high_risk": 1 if risk_level == "HIGH" else 0,
        "received_at": datetime.utcnow().isoformat(),
    }

    file_exists = SESSIONS_CSV.exists() and SESSIONS_CSV.stat().st_size > 0

    with open(SESSIONS_CSV, "a", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(f, fieldnames=row.keys())

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


# ------------------------------------------------------------
# Routes
# ------------------------------------------------------------


@app.post("/sessions", status_code=status.HTTP_201_CREATED)
async def create_session(
    background_tasks: BackgroundTasks,
    session: str = Form(...),
    face_image: UploadFile = File(...),
    voice_audio: UploadFile = File(...)
) -> Dict[str, Any]:
    session_start_time = time.time()
    session_errors = []
    session_logger = None # Will be initialized once session_id is known

    # Log initial request reception
    logger.info(f"REQUEST_RECEIVED - START: New session request received.")

    # ------------------------------------------------------------
    # Parse JSON session (DATA_VALIDATION Stage)
    # ------------------------------------------------------------
    data_validation_start = time.time()
    session_data = {}
    session_obj: Optional[SessionIn] = None
    session_id: str = "UNKNOWN_SESSION" # Default for early errors

    try:
        session_data = json.loads(session)
        # Handle case where flutter multipart request double-escapes the JSON string
        if isinstance(session_data, str):
            session_data = json.loads(session_data)
        
        session_obj = SessionIn(**session_data)
        session_id = session_obj.session_id # Session ID is now known

        session_logger = SessionLogger(session_id, LOGS_DIR)
        session_logger.info("DATA_VALIDATION", "START", "Parsing session JSON and validating data.")
        session_logger.info("DATA_VALIDATION", "INFO", f"Session ID: {session_id}, App Version: {session_obj.app_version}")
        session_logger.debug("DATA_VALIDATION", "DEBUG", f"Raw Session Data: {json.dumps(session_data, indent=2)}")
        session_logger.info("DATA_VALIDATION", "END", f"Validation completed. Duration: {time.time() - data_validation_start:.2f}s")

    except json.JSONDecodeError as e:
        logger.error(f"DATA_VALIDATION - ERROR: Invalid JSON payload: {str(e)}", exc_info=True)
        session_errors.append({"stage": "DATA_VALIDATION", "type": "JSONDecodeError", "message": str(e)})
        return {
            "status": "error",
            "message": f"Invalid JSON payload: {str(e)}"
        }
    except Exception as e:
        # Catch pydantic validation errors or other general parsing issues
        logger.error(f"DATA_VALIDATION - ERROR: Session data validation failed: {str(e)}", exc_info=True)
        session_errors.append({"stage": "DATA_VALIDATION", "type": type(e).__name__, "message": str(e)})
        return {
            "status": "error",
            "message": f"Session data validation failed: {str(e)}"
        }
    finally:
        if not session_logger: # If session_id was never successfully extracted
            session_logger = SessionLogger(session_id, LOGS_DIR) # Fallback logger


    # --------------------------------------------
    # Save uploaded media (FILE_SAVE Stage)
    # --------------------------------------------
    file_save_start = time.time()
    face_path = Path()
    voice_path = Path()
    try:
        session_logger.info("FILE_SAVE", "START", "Saving uploaded media files.")
        
        # Use extensions from uploaded files
        face_ext = face_image.filename.split('.')[-1] if face_image.filename and '.' in face_image.filename else "jpg"
        voice_ext = voice_audio.filename.split('.')[-1] if voice_audio.filename and '.' in voice_audio.filename else "wav"

        face_path = UPLOAD_DIR / f"{session_obj.session_id}_face.{face_ext}"
        voice_path = UPLOAD_DIR / f"{session_obj.session_id}_voice.{voice_ext}"

        with open(face_path, "wb") as f:
            f.write(await face_image.read())
        session_logger.info("FILE_SAVE", "INFO", f"Saved face image: {face_path}")

        with open(voice_path, "wb") as f:
            f.write(await voice_audio.read())
        session_logger.info("FILE_SAVE", "INFO", f"Saved voice audio: {voice_path}")
        
        session_logger.info("FILE_SAVE", "END", f"File saving completed. Duration: {time.time() - file_save_start:.2f}s")

    except Exception as e:
        session_logger.error("FILE_SAVE", "ERROR", "Failed to save uploaded files.", exc=e)
        session_errors.append({"stage": "FILE_SAVE", "type": type(e).__name__, "message": str(e)})
        return {
            "status": "error",
            "message": "Failed to save uploaded files"
        }

    # --------------------------------------------
    # Explicit questionnaire features (Implicit stage, part of MENTAL_ENGINE preparation)
    # --------------------------------------------
    module_averages = {}
    for mod in ["mood", "anxiety", "social", "sleep", "energy", "cognitive"]:
        score_obj = session_obj.module_scores.get(mod)
        module_averages[mod] = score_obj.average_score if score_obj else 0.0
    session_logger.info("MENTAL_ENGINE_PREP", "INFO", f"Extracted module averages: {module_averages}")

    # --------------------------------------------
    # Extract latency features (Implicit stage, part of MENTAL_ENGINE preparation)
    # --------------------------------------------
    latencies = []
    avg_latency = 0.0

    if session_obj.responses:
        try:
            times = [datetime.fromisoformat(r.answered_at) for r in session_obj.responses]
            for i in range(1, len(times)):
                delta = (times[i] - times[i - 1]).total_seconds()
                latencies.append(delta)

            if latencies:
                avg_latency = sum(latencies) / len(latencies)
            session_logger.info("MENTAL_ENGINE_PREP", "INFO", f"Calculated average latency: {avg_latency:.2f}s across {len(latencies)} intervals.")
        except Exception as e:
            session_logger.error("MENTAL_ENGINE_PREP", "ERROR", "Failed to calculate response latencies.", exc=e)
            session_errors.append({"stage": "MENTAL_ENGINE_PREP", "type": type(e).__name__, "message": str(e)})
    else:
        session_logger.info("MENTAL_ENGINE_PREP", "INFO", "No responses provided, latency calculation skipped.")

    # --------------------------------------------
    # Text input (Implicit stage, part of MENTAL_ENGINE preparation)
    # --------------------------------------------
    free_text = (session_obj.user_text or "").strip()
    session_logger.info("MENTAL_ENGINE_PREP", "INFO", f"User text length: {len(free_text)} characters.")

    # --------------------------------------------
    # Affect pipeline (Face + Voice) (AFFECT_PIPELINE Stage)
    # --------------------------------------------
    affect_pipeline_start = time.time()
    affect_features = []
    try:
        session_logger.info("AFFECT_PIPELINE", "START", "Starting multimodal affect pipeline (Face + Voice).")
        affect_features = run_affect_pipeline(
            str(face_path),
            str(voice_path),
            session_logger # Pass the logger instance
        )
        if affect_features is None: # ensure it's always a list even if affect_runner returns None
            affect_features = []
        session_logger.info("AFFECT_PIPELINE", "INFO", f"Affect features (first 5 elements): {affect_features[:5]}...")
        session_logger.info("AFFECT_PIPELINE", "END", f"Affect pipeline completed. Duration: {time.time() - affect_pipeline_start:.2f}s")
    except Exception as e:
        session_logger.error("AFFECT_PIPELINE", "ERROR", "Multimodal affect pipeline failed.", exc=e)
        session_errors.append({"stage": "AFFECT_PIPELINE", "type": type(e).__name__, "message": str(e)})
        affect_features = [] # Fallback to empty list

    # --------------------------------------------
    # Calculate Results (MENTAL_ENGINE Stage)
    # --------------------------------------------
    mental_engine_start = time.time()
    engine_output = {}
    risk = 0.0
    risk_level = "UNKNOWN"
    consistency = 0.0

    try:
        session_logger.info("MENTAL_ENGINE", "START", "Starting Mental State Engine.")
        session_logger.info("MENTAL_ENGINE", "INFO", f"Input to engine - Modules: {len(module_averages)} | Text present: {len(free_text)>0} | Latencies: {len(latencies)} | Affect features: {len(affect_features)}")
        
        engine_output = run_pipeline(
            module_averages,
            free_text,
            latencies,
            affect_features
        )
        risk = engine_output.get("risk_score", 0.0)
        risk_level = engine_output.get("risk_level", "UNKNOWN")
        consistency = engine_output.get("consistency", 0.0)

        session_logger.info("MENTAL_ENGINE", "INFO", f"Engine output - Risk Score: {risk:.4f}, Risk Level: {risk_level}, Consistency: {consistency:.2f}")
        session_logger.debug("MENTAL_ENGINE", "DEBUG", f"Full Engine Output: {engine_output}")
        session_logger.info("MENTAL_ENGINE", "END", f"Mental State Engine completed. Duration: {time.time() - mental_engine_start:.2f}s")
    except Exception as e:
        session_logger.error("MENTAL_ENGINE", "ERROR", "Mental State Engine failed.", exc=e)
        session_errors.append({"stage": "MENTAL_ENGINE", "type": type(e).__name__, "message": str(e)})
        return {"status": "error", "message": f"Mental State Engine failed: {str(e)}"} # Critical failure, cannot proceed

    # --------------------------------------------
    # Statistical baseline normalization (BASELINE Stage)
    # --------------------------------------------
    baseline_start = time.time()
    risk_z = 0.0
    latency_z = 0.0
    quality_flags = []
    try:
        session_logger.info("BASELINE", "START", "Performing statistical baseline normalization.")
        baseline_data = load_baseline()
        session_logger.info("BASELINE", "INFO", f"Loaded baseline with {len(baseline_data.get('risk_scores', []))} risk scores and {len(baseline_data.get('latencies', []))} latencies.")

        risk_z = compute_z_score(risk, baseline_data.get("risk_scores", []))
        latency_z = compute_z_score(avg_latency, baseline_data.get("latencies", []))
        session_logger.info("BASELINE", "INFO", f"Risk Z-Score: {risk_z:.2f}, Latency Z-Score: {latency_z:.2f}")

        if abs(risk_z) > 2:
            quality_flags.append("risk_outlier")
            session_logger.warning("BASELINE", "WARNING", f"Risk score {risk:.4f} is an outlier (Z={risk_z:.2f}).")

        if abs(latency_z) > 2:
            quality_flags.append("latency_outlier")
            session_logger.warning("BASELINE", "WARNING", f"Average latency {avg_latency:.2f}s is an outlier (Z={latency_z:.2f}).")

        update_baseline(risk, avg_latency)
        session_logger.info("BASELINE", "INFO", "Baseline updated with current session's risk and latency.")
        session_logger.info("BASELINE", "END", f"Baseline processing completed. Duration: {time.time() - baseline_start:.2f}s")
    except Exception as e:
        session_logger.error("BASELINE", "ERROR", "Baseline processing failed.", exc=e)
        session_errors.append({"stage": "BASELINE", "type": type(e).__name__, "message": str(e)})

    # --------------------------------------------
    # Sync High Risk Flag (Implicit stage)
    # --------------------------------------------
    is_high = (risk_level == "HIGH")
    session_logger.info("RISK_FLAG", "INFO", f"Session identified as high risk: {is_high}")

    # --------------------------------------------
    # RAG Analysis & Graph Generation (RAG_GRAPH_GENERATION Stage)
    # --------------------------------------------
    rag_graph_start = time.time()
    final_therapy_plan = None
    final_graph_path = None
    try:
        session_logger.info("RAG_GRAPH_GENERATION", "START", "Starting synchronous RAG analysis and therapy graph generation.")
        
        rag_state = {
            "emotion": risk_level.lower(),
            "risk_score": risk,
            "signals": quality_flags
        }
        session_logger.info("RAG_GRAPH_GENERATION", "INFO", f"Input to LLM for therapy plan: {rag_state}")
        
        # Synchronously generate therapy plan
        final_therapy_plan = await run_in_threadpool(rag_service.generate_therapy_plan, rag_state)
        session_logger.info("RAG_GRAPH_GENERATION", "INFO", f"Generated therapy plan (summary): {final_therapy_plan.get('summary', 'N/A')}")
        
        # Synchronously generate graph
        # therapy_graph.generate_roadmap should return a relative path like "/graphs/session_ID.png"
        graph_relative_url = await run_in_threadpool(therapy_graph.generate_roadmap, session_obj.session_id, final_therapy_plan)
        
        # Construct absolute path for verification
        if graph_relative_url:
            graph_filename = Path(graph_relative_url).name # e.g., session_ID.png
            graph_abs_path = GRAPHS_DIR / graph_filename

            # Verify file exists
            if graph_abs_path.exists():
                final_graph_path = graph_relative_url # Store the URL for the frontend
                session_logger.info("RAG_GRAPH_GENERATION", "INFO", f"Graph generated successfully. Local path: {graph_abs_path}")
                session_logger.debug("RAG_GRAPH_GENERATION", "DEBUG", f"[GRAPH] Generated at: {final_graph_path}")
            else:
                session_logger.error("RAG_GRAPH_GENERATION", "ERROR", f"Generated graph file not found on disk at {graph_abs_path}. Returned URL: {graph_relative_url}")
                session_errors.append({"stage": "RAG_GRAPH_GENERATION", "type": "FileNotFound", "message": f"Graph file not created at {graph_abs_path}"})
                final_graph_path = None # Ensure it's explicitly None if not found
        else:
            session_logger.warning("RAG_GRAPH_GENERATION", "WARNING", "Graph generation returned None. Likely missing Graphviz 'dot' executable.")
            final_graph_path = None

        session_logger.info("RAG_GRAPH_GENERATION", "END", f"RAG analysis and graph generation completed. Duration: {time.time() - rag_graph_start:.2f}s")
    except Exception as e:
        session_logger.error("RAG_GRAPH_GENERATION", "ERROR", "RAG analysis or therapy graph generation failed.", exc=e)
        session_errors.append({"stage": "RAG_GRAPH_GENERATION", "type": type(e).__name__, "message": str(e)})

    # --------------------------------------------
    # Store results (STORAGE Stage)
    # --------------------------------------------
    storage_start = time.time()
    try:
        session_logger.info("STORAGE", "START", "Storing session results to JSON and CSV.")
        session_record = session_obj.model_dump()
        session_record["engine_output"] = engine_output
        session_record["risk_score"] = risk
        session_record["risk_level"] = risk_level
        session_record["risk_z_score"] = risk_z
        session_record["latency_z_score"] = latency_z
        session_record["quality_flags"] = quality_flags
        session_record["therapy_plan"] = final_therapy_plan
        session_record["graph_path"] = final_graph_path

        _append_json(session_record)
        session_logger.info("STORAGE", "INFO", "Appended session data to JSON log.")
        _append_csv(session_obj, risk, risk_level)
        session_logger.info("STORAGE", "INFO", "Appended session data to CSV log.")
        session_logger.info("STORAGE", "END", f"Storage completed. Duration: {time.time() - storage_start:.2f}s")
    except Exception as e:
        session_logger.error("STORAGE", "ERROR", "Failed to store session results.", exc=e)
        session_errors.append({"stage": "STORAGE", "type": type(e).__name__, "message": str(e)})

    # --------------------------------------------
    # API response (Instant) (RESPONSE Stage)
    # --------------------------------------------
    response_start = time.time()
    response_payload = {
        "status": "ok",
        "session_id": session_obj.session_id,
        "risk_score": risk,
        "risk_level": risk_level,
        "consistency": consistency,
        "risk_z_score": risk_z,
        "latency_z_score": latency_z,
        "quality_flags": quality_flags,
        "graph_path": final_graph_path
    }
    session_logger.info("RESPONSE", "START", "Preparing API response.")
    session_logger.info("RESPONSE", "END", f"API response prepared. Duration: {time.time() - response_start:.2f}s")
    
    # --------------------------------------------
    # Session Summary (SUMMARY Stage)
    # --------------------------------------------
    total_session_time = time.time() - session_start_time
    session_logger.info("SUMMARY", "REPORT", 
        f"Total Session Time: {total_session_time:.2f}s, "
        f"Final Risk Score: {risk:.4f}, "
        f"Risk Level: {risk_level}, "
        f"Consistency: {consistency:.2f}, "
        f"Errors: {len(session_errors)}"
    )
    for error_detail in session_errors:
        session_logger.error("SUMMARY", "ERROR_DETAIL", f"Error in stage {error_detail['stage']}: {error_detail['message']}")

    session_logger.close() # Close the session-specific log file handler
    return response_payload


class MentalStateIn(BaseModel):
    emotion: str
    risk_score: float
    signals: List[str] = Field(default_factory=list)
    session_id: Optional[str] = None





class ChatQuery(BaseModel):
    query: str
    session_id: Optional[str] = None


from starlette.concurrency import run_in_threadpool

@app.post("/chat")
async def chat(data: ChatQuery):
    """
    Interactive RAG-based chat. (Async to prevent blocking)
    """
    print(f"RAG Chat Request: {data.query}")
    try:
        response = await run_in_threadpool(rag_service.chat, data.query, data.session_id)
        return {"status": "ok", "response": response}
    except Exception as e:
        print(f"Chat error: {e}")
        return {"status": "error", "message": str(e)}


@app.get("/session-history")
async def get_session_history():
    """
    Returns time-series risk data for progress visualization.
    """
    history = []
    if SESSIONS_JSON.exists():
        with open(SESSIONS_JSON, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    history.append({
                        "session_id": data.get("session_id"),
                        "timestamp": data.get("received_at") or data.get("started_at"),
                        "risk_score": data.get("risk_score") or data.get("engine_output", {}).get("risk_score", 0.0),
                        "risk_level": data.get("risk_level") or data.get("engine_output", {}).get("risk_level", "UNKNOWN")
                    })
                except:
                    continue
    
    # Sort by timestamp
    history.sort(key=lambda x: x["timestamp"] if x["timestamp"] else "")
    return {"status": "ok", "history": history}


@app.get("/health")
async def health():

    return {
        "status": "ok",
        "time": datetime.utcnow().isoformat(),
    }
