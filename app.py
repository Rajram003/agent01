import base64
import os
import tempfile
from typing import Any

from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "0.2"))


class SpeechService:
    def __init__(self) -> None:
        import pyttsx3

        self._engine = pyttsx3.init()

    def synthesize(self, text: str) -> bytes:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_audio:
            audio_path = temp_audio.name
        try:
            self._engine.save_to_file(text, audio_path)
            self._engine.runAndWait()
            with open(audio_path, "rb") as audio_file:
                return audio_file.read()
        finally:
            if os.path.exists(audio_path):
                os.remove(audio_path)


_speech_service = None
_response_engine = None
_whisper_model = None


def get_speech_service() -> SpeechService:
    global _speech_service
    if _speech_service is None:
        _speech_service = SpeechService()
    return _speech_service


def get_response_engine():
    global _response_engine
    if _response_engine is None:
        from response_engine import ResponseEngine

        _response_engine = ResponseEngine()
    return _response_engine


def get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        import whisper

        _whisper_model = whisper.load_model(WHISPER_MODEL)
    return _whisper_model


@app.route("/")
def index() -> str:
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask() -> Any:
    if "audio" not in request.files:
        return jsonify({"error": "Missing audio file."}), 400

    audio_file = request.files["audio"]
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_audio:
        audio_path = temp_audio.name
        audio_file.save(audio_path)

    try:
        whisper_model = get_whisper_model()
        transcription = whisper_model.transcribe(audio_path)
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)

    query_text = transcription.get("text", "").strip()
    try:
        response_engine = get_response_engine()
    except (FileNotFoundError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 500

    retrieval = response_engine.retrieve(query_text) if query_text else None
    if retrieval and retrieval.score >= SCORE_THRESHOLD:
        answer = response_engine.format_answer(retrieval.text)
    else:
        answer = "The document does not contain this information."

    audio_bytes = get_speech_service().synthesize(answer)
    payload = {
        "transcript": query_text,
        "answer": answer,
        "audio": base64.b64encode(audio_bytes).decode("utf-8"),
    }
    return jsonify(payload)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
