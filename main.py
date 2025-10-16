# from fastapi import FastAPI, HTTPException, Form, UploadFile, File
# from fastapi.middleware.cors import CORSMiddleware
# from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
# from fastapi.staticfiles import StaticFiles
# from pathlib import Path
# import os
# from llm import summary_meeting_agent
# from schemas import SummarizeResponse
# from utils import create_documents_from_text
# from stuff_summary import chain, Document
# from asr_service import transcribe_audio

# app = FastAPI(title="Meeting Summarizer API")

# # Serve frontend `index.html` and other static assets from the project root
# BASE_DIR = Path(__file__).resolve().parent
# app.mount("/static", StaticFiles(directory=str(BASE_DIR)), name="static")

# @app.get("/", response_class=HTMLResponse, summary="Serve frontend index.html")
# async def serve_index():
#     index_path = BASE_DIR / "index.html"
#     if index_path.exists():
#         return FileResponse(index_path)
#     raise HTTPException(status_code=404, detail="index.html not found")



# SUPPORTED_LANGUAGES = {"en", "zh", "zh-TW", "zh-CN"}


# @app.post("/summarize", summary="Summarize a meeting transcript", response_model=SummarizeResponse)
# async def summarize(
#     transcript: str = Form(..., description="Meeting transcript"),
#     language: str = Form(..., description="Language of the transcript (e.g., en, zh-TW)")
# ):
#     if not transcript.strip():
#         raise HTTPException(status_code=400, detail="INVALID_TRANSCRIPT")

#     if language not in SUPPORTED_LANGUAGES:
#         raise HTTPException(status_code=422, detail="UNSUPPORTED_LANGUAGE")

#     try:
#         documents = create_documents_from_text(transcript)
#         result = summary_meeting_agent.invoke({
#             "contents": [doc.page_content for doc in documents],
#             "language": language
#         })
#         structured = result["output"]
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"PROCESSING_FAILED: {str(e)}")

#     return JSONResponse(status_code=200, content=structured.dict())


# @app.post("/summarize_text", summary="Summarize meeting transcript")
# async def summarize_meeting(
#     transcript: str = Form(..., description="Meeting transcript (raw text)"),
#     language: str = Form(..., description="Language code: en, zh, zh-CN, zh-TW")
# ):
#     if not transcript.strip():
#         raise HTTPException(status_code=400, detail="Transcript is empty")

#     if language not in SUPPORTED_LANGUAGES:
#         raise HTTPException(status_code=422, detail=f"Unsupported language: {language}")

#     try:
#         doc = Document(page_content=transcript)
#         result = chain.invoke({"context": [doc], "language": language})
#         output = result.content if hasattr(result, "content") else str(result)

#         return JSONResponse(
#             status_code=200,
#             content={"summary": output}
#         )
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Summary failed: {str(e)}")


# import tempfile
# import os

# SUPPORTED_LANGUAGES = {"en", "zh", "zh-CN", "zh-TW"}

# @app.post("/summarize_audio", summary="Summarize meeting audio from link")
# async def summarize_meeting_audio(
#     audio_url: str = Form(..., description="Public URL to the audio file"),
#     language: str = Form(..., description="Language code: en, zh, zh-CN, zh-TW")
# ):
#     if language not in SUPPORTED_LANGUAGES:
#         raise HTTPException(status_code=422, detail="UNSUPPORTED_LANGUAGE")

#     try:
#         # Transcribe directly from URL
#         transcript = transcribe_audio(audio_url, language="zh")

#         if not transcript.strip():
#             raise HTTPException(status_code=400, detail="Transcript is empty after transcription")

#         # Summarize transcript with your LLM pipeline
#         documents = create_documents_from_text(transcript)
#         result = summary_meeting_agent.invoke({
#             "contents": [doc.page_content for doc in documents],
#             "language": language,
#         })
#         structured = result["output"]

#         return JSONResponse(
#             status_code=200,
#             content={
#                 "transcript": transcript,
#                 "summary": structured.dict()
#             }
#         )

#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Audio summary failed: {str(e)}")
# @app.get("/ping")
# async def ping():
#     return {"status": "healthy"}

# if __name__ == "__main__":
#     import uvicorn
#     # Get port from environment variable, default to 5012
#     port = int(os.environ.get("PORT", 80))
    
#     print(f"Starting FastAPI server on port {port}")
#     print(f"Health check endpoint available at /ping")
    
#     uvicorn.run(app, host="0.0.0.0", port=port)



import runpod
from llm import summary_meeting_agent
from schemas import SummarizeResponse
from utils import create_documents_from_text
from stuff_summary import chain, Document
from asr_service import transcribe_audio

SUPPORTED_LANGUAGES = {"en", "zh", "zh-CN", "zh-TW"}

def handler(job):
    """
    RunPod Serverless handler.
    `job` là dict dạng:
    {
        "input": {
            "task": "summarize" | "summarize_text" | "summarize_audio",
            "transcript": "...",        # cho summarize, summarize_text
            "audio_url": "...",         # cho summarize_audio
            "language": "en|zh|zh-CN|zh-TW"
        }
    }
    """
    inp = job["input"]

    task = inp.get("task")
    language = inp.get("language", "en")

    if language not in SUPPORTED_LANGUAGES:
        return {"error": f"UNSUPPORTED_LANGUAGE: {language}"}

    try:
        if task == "summarize":
            transcript = inp.get("transcript", "").strip()
            if not transcript:
                return {"error": "INVALID_TRANSCRIPT"}

            documents = create_documents_from_text(transcript)
            result = summary_meeting_agent.invoke({
                "contents": [doc.page_content for doc in documents],
                "language": language
            })
            structured = result["output"]
            return {"summary": structured.dict()}

        elif task == "summarize_text":
            transcript = inp.get("transcript", "").strip()
            if not transcript:
                return {"error": "Transcript is empty"}

            doc = Document(page_content=transcript)
            result = chain.invoke({"context": [doc], "language": language})
            output = result.content if hasattr(result, "content") else str(result)
            return {"summary": output}

        elif task == "summarize_audio":
            audio_url = inp.get("audio_url")
            if not audio_url:
                return {"error": "audio_url is required"}

            transcript = transcribe_audio(audio_url, language=language)
            if not transcript.strip():
                return {"error": "Transcript is empty after transcription"}

            documents = create_documents_from_text(transcript)
            result = summary_meeting_agent.invoke({
                "contents": [doc.page_content for doc in documents],
                "language": language
            })
            structured = result["output"]

            return {
                "transcript": transcript,
                "summary": structured.dict()
            }

        elif task == "ping":
            return {"status": "healthy"}

        else:
            return {"error": f"Unknown task: {task}"}

    except Exception as e:
        return {"error": f"PROCESSING_FAILED: {str(e)}"}


# RunPod entrypoint
runpod.serverless.start({"handler": handler})
