"""
CareVoice — Flask backend
Run:  python app.py
Then open http://localhost:5000 in your browser

Env vars needed:
    HUME_API_KEY  — from platform.hume.ai
    GROQ_API_KEY  — from console.groq.com (free, no credit card)
"""

import os, json, tempfile, sys
from groq import Groq
import assemblyai as aai
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY", "your-groq-key"))
aai.settings.api_key = os.environ.get("ASSEMBLYAI_API_KEY", "your-assemblyai-key")

# ── Transcribe & Sentiment ────────────────────────────────────────────────────

def transcribe_with_sentiment(path):
    """Transcribe audio with AssemblyAI and extract sentiment."""
    config = aai.TranscriptionConfig(
        sentiment_analysis=True,
        speech_models=["universal-3-pro"]
    )
    transcriber = aai.Transcriber(config=config)
    result = transcriber.transcribe(path)

    # Extract average sentiment from segments
    sentiments = {"POSITIVE": 0, "NEGATIVE": 0, "NEUTRAL": 0}
    if result.sentiment_analysis:
        for segment in result.sentiment_analysis:
            sentiments[segment.sentiment] += segment.confidence

    # Normalize to 0-1
    total = sum(sentiments.values()) or 1
    emotions = [
        {"name": "Joy", "score": round(sentiments["POSITIVE"] / total, 3)},
        {"name": "Calmness", "score": round(sentiments["NEUTRAL"] / total, 3)},
        {"name": "Distress", "score": round(sentiments["NEGATIVE"] / total, 3)},
    ]

    return result.text, emotions

# ── Map AssemblyAI sentiment to care emotions ──────────────────────────────────

SENTIMENT_MAPPING = {
    "POSITIVE": {"label": "Content", "insight": "Positive state — great time for conversation or light activity."},
    "NEUTRAL": {"label": "Calm", "insight": "Good moment for activities or personal care tasks."},
    "NEGATIVE": {"label": "Distressed", "insight": "May be in pain or fear. Use slow, gentle reassurance and soft touch."},
}

def map_assemblyai_emotions(emotions: list) -> dict:
    """Map AssemblyAI sentiment scores to care emotion categories."""
    scores = {}
    for e in emotions:
        if e["name"] == "Joy":
            sentiment = "POSITIVE"
        elif e["name"] == "Calmness":
            sentiment = "NEUTRAL"
        else:  # Distress
            sentiment = "NEGATIVE"

        mapping = SENTIMENT_MAPPING[sentiment]
        label = mapping["label"]
        scores[label] = max(scores.get(label, 0), e["score"])

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    dominant = ranked[0][0] if ranked else "Calm"

    return {
        "dominant": dominant,
        "insight": SENTIMENT_MAPPING[{v["label"]: k for k, v in SENTIMENT_MAPPING.items()}[dominant]]["insight"],
        "emotions": [{"label": k, "score": round(v * 100)} for k, v in ranked]
    }

# ── Groq intent interpretation ────────────────────────────────────────────────

def interpret_intent(transcript: str) -> str:
    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": """You are an expert in dementia communication.
People with dementia often use indirect or substituted words to express needs.
Given a transcript, infer the most likely underlying need in one concise sentence.
Focus on practical needs a caretaker can act on. Examples:
- "I want to go home" → feeling unsafe or disoriented, not literally wanting to leave
- "Cookie" → may be expressing hunger, comfort, or a childhood memory
- "Where is everyone?" → likely feeling lonely or fearful
- Repeated words or phrases → signals urgency or an unmet need
- Trailing or incomplete sentences → word-finding difficulty; don't interpret too literally
If the meaning seems straightforward, say so briefly."""},
            {"role": "user", "content": f'Transcript: "{transcript}"'}
        ]
    )
    return response.choices[0].message.content.strip()

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyse", methods=["POST"])
def analyse():
    audio = request.files.get("audio")
    if not audio:
        return jsonify({"error": "No audio received"}), 400

    fd, path = tempfile.mkstemp(suffix=".webm")
    os.close(fd)
    audio.save(path)

    try:
        transcript, assemblyai_emotions = transcribe_with_sentiment(path)
        print(f"Transcript: {transcript!r}")
        print(f"Sentiments: {assemblyai_emotions}")
        sys.stdout.flush()

        # Reject common Whisper hallucinations on silence
        clean = transcript.strip().lower()
        hallucinations = ['thank you', 'you', 'thanks', 'thank you for watching']

        if clean in hallucinations or clean == '' or \
           all(word in hallucinations for word in clean.split() if word.strip('.,!?')):
            return jsonify({
                "error": "No speech detected — microphone may be muted or not capturing audio. Please:\n1. Check mic is enabled in Windows Settings\n2. Unmute the browser tab\n3. Speak loudly and clearly\n4. Try again"
            }), 400

        if len(clean.split()) < 2:
            return jsonify({
                "error": f"Speech too short to analyze. Please speak a complete sentence."
            }), 400

        result = map_assemblyai_emotions(assemblyai_emotions)
        result["transcript"] = transcript
        result["intent"] = interpret_intent(transcript)
        return jsonify(result)
    except Exception as e:
        print(f"ERROR in /analyse: {e}")
        sys.stdout.flush()
        return jsonify({"error": str(e)}), 500
    finally:
        os.unlink(path)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
