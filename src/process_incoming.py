import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib
import requests
from read_chunks import create_embedding


import requests

def inference(prompt):
    url = "http://localhost:11434/api/generate"

    r = requests.post(
        url,
        json={
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False
        }
    )

    print("URL:", r.request.url)
    print("Status:", r.status_code)
    print("Response:", r.text)

    r.raise_for_status()

    return r.json()


df = joblib.load("embeddings.joblib")

incoming_query = input("Ask a Question: ")

question_embedding = create_embedding([incoming_query])[0]

similarities = cosine_similarity(
    np.vstack(df["embedding"]),
    [question_embedding]
).flatten()

top_results = 5

max_indx = similarities.argsort()[::-1][:top_results]

new_df = df.iloc[max_indx]

prompt = f"""
I am teaching web development in my Sigma web development course.

Below are subtitle chunks:

{new_df[["title", "number", "start", "end", "text"]].to_json(orient="records", force_ascii=False)}

----------------------------------

User Question:
"{incoming_query}"

Instructions:

1. Answer ONLY from the provided video chunks.
2. Convert the start and end times from seconds into MM:SS format (or HH:MM:SS if over an hour). Never display raw seconds.
3. Mention:
   - Video number
   - Video title
   - Timestamp range
   - A short explanation of what is taught there.
4. If the answer spans multiple chunks, merge them into one continuous timestamp when appropriate.
5. If the answer is not present in the provided chunks, clearly say that you couldn't find it in these retrieved video sections.
6. Do not mention JSON, chunks, embeddings, or retrieval.

Example format:

📹 Video 11 – Semantic Tags in HTML
⏱ Timestamp: 12:35 – 14:10

This section explains semantic HTML tags such as <header>, <nav>, <main>, <section>, and <footer>, along with why they improve accessibility and SEO.

I recommend watching this portion of Video 11.

If the answer is unrelated to the course, politely say you can only answer questions related to the course.
"""

with open("prompt.txt", "w", encoding="utf-8") as f:
    f.write(prompt)

result = inference(prompt)

if result:
    response = result["response"]
    print(response)

    with open("response.txt", "w", encoding="utf-8") as f:
        f.write(response)