import os, json, shutil, subprocess, uuid
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI

client = OpenAI()
app = FastAPI()
os.makedirs("uploads", exist_ok=True)
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")


def extract_audio(video_path, audio_path):
    subprocess.run(
        ["ffmpeg", "-y", "-i", video_path, "-vn", "-ac", "1",
         "-ar", "16000", "-b:a", "48k", audio_path],
        check=True,
    )


def transcribe(audio_path):
    with open(audio_path, "rb") as f:
        result = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            language="ar",
            response_format="verbose_json",
            timestamp_granularities=["segment"],
        )
    return [
        {"start": s.start, "end": s.end, "text": s.text}
        for s in result.segments
    ]


def find_terms(segments):
    transcript = "\n".join(
        f"[{s['start']:.1f}] {s['text']}" for s in segments
    )
    prompt = (
        "ده نص فيديو عربي عن برنامج شارك تانك مع التوقيتات بالثواني. "
        "اطلّع كل المصطلحات التجارية والمالية اللي بتظهر فيه "
        "(زي valuation, equity, royalty, margin, burn rate). "
        "لكل مصطلح رجّع: term (المصطلح), time (الثانية اللي ظهر عندها "
        "أول مرة), explanation (شرح بسيط بالعامية المصرية في جملتين "
        "بالكتير مع مثال). "
        "رجّع JSON بس بالشكل: {\"terms\": [ ... ]} من غير أي كلام تاني.\n\n"
        + transcript
    )
    resp = client.chat.completions.create(
        model="gpt-4o",
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    return json.loads(resp.choices[0].message.content)["terms"]


@app.post("/process")
async def process(file: UploadFile = File(...)):
    vid_id = uuid.uuid4().hex[:8]
    video_path = f"uploads/{vid_id}.mp4"
    audio_path = f"uploads/{vid_id}.mp3"
    with open(video_path, "wb") as out:
        shutil.copyfileobj(file.file, out)
    extract_audio(video_path, audio_path)
    segments = transcribe(audio_path)
    terms = find_terms(segments)
    terms.sort(key=lambda t: t["time"])
    return JSONResponse({"video": f"/{video_path}", "terms": terms})


@app.get("/")
async def home():
    return FileResponse("index.html")
