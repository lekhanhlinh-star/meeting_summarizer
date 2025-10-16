import whisperx 
import os

whisperx_model = os.getenv("WHISPERX_MODEL", "LinhKL2002/taiwanese_asr")
device = os.getenv("DEVICE", "cuda" if os.getenv("USE_CUDA", "true").lower() == "true" else "cpu")
print(f"Loading WhisperX model '{whisperx_model}' on device '{device}'")
model = whisperx.load_model(whisperx_model, device)
model_a, metadata = whisperx.load_align_model(language_code="zh", device=device)

def transcribe_audio(file_path: str, language: str = "en"):
    print(f"Transcribing audio file '{file_path}' with language '{language}'")
    result = model.transcribe(file_path, language=language)
    result_aligned = whisperx.align(result["segments"], model_a, metadata, file_path, device)
    transcript = " ".join([seg["text"] for seg in result_aligned["segments"]])
    return transcript

if __name__ == "__main__":
    test_file = "星期三 下午3-56.m4a"
    print(transcribe_audio(test_file, language="en"))