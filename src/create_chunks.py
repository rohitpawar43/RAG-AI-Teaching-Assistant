import whisper
import json
import os

model = whisper.load_model("large-v2")

os.makedirs("jsons", exist_ok=True)

for audio in os.listdir("audios"):

    # if "_" not in audio:
    #     continue

    number, rest = audio.split("_", 1)
    title = os.path.splitext(rest)[0]

    print(f"Processing: {audio}")

    result = model.transcribe(
        audio=f"audios/{audio}",
        language="hi",
        task="translate",
        word_timestamps=False
    )

    output = {
        "number": number,
        "title": title,
        "text": result["text"].strip()
    }

    output_file = os.path.join("jsons", f"{number}_{title}.json")

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=4)

print("Done!")