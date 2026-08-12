import requests
import os
import json
import pandas as pd
import joblib


def create_embedding(text_list, batch_size=32):
    all_embeddings = []

    total_batches = (len(text_list) + batch_size - 1) // batch_size

    for i in range(0, len(text_list), batch_size):
        batch = text_list[i:i + batch_size]

        print(f"Embedding batch {i//batch_size + 1}/{total_batches}")

        r = requests.post(
            "http://localhost:11434/api/embed",
            json={
                "model": "bge-m3",
                "input": batch
            }
        )

        r.raise_for_status()

        data = r.json()

        if "embeddings" not in data:
            print(data)
            raise Exception("Embedding API failed.")

        all_embeddings.extend(data["embeddings"])

    return all_embeddings


if __name__ == "__main__":

    jsons = os.listdir("jsons")  # List all the jsons

    my_dicts = []
    chunk_id = 0

    for json_file in jsons:

        with open(f"jsons/{json_file}", "r", encoding="utf-8") as f:
            content = json.load(f)

        print(f"Creating Embeddings for {json_file}")

        embeddings = create_embedding([c["text"] for c in content["chunks"]])

        for chunk, embedding in zip(content["chunks"], embeddings):
            chunk["chunk_id"] = chunk_id
            chunk["embedding"] = embedding
            chunk_id += 1
            my_dicts.append(chunk)

    df = pd.DataFrame.from_records(my_dicts)

    joblib.dump(df, "embeddings.joblib")

    print("Embeddings saved successfully.")