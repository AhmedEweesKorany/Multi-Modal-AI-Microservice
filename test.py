import whisper

model = whisper.load_model("base")  # models: tiny, base, small, medium, large
result = model.transcribe("./testt ewees.mp3", language="en")
print(result["text"])
