from pypdf import PdfReader
import chromadb

client = chromadb.Client()
collection = client.get_or_create_collection(name="pdf_chunks")

from openai import OpenAI
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"),
                       base_url="https://openrouter.ai/api/v1")








reader = PdfReader("sample.pdf")

print(f"Number of pages: {len(reader.pages)}")

text = ""

for page in reader.pages:
    text += page.extract_text()

sentences = [
    s.strip() for s in text.split(".") if len(s.strip()) > 0
]


# We will split the sentences into chunks of 3 sentences each
chunk_size = 3

chunks = []

for i in range(0, len(sentences), chunk_size):
    chunk = " ".join(sentences[i : i + chunk_size])
    chunks.append(chunk)


collection.add(
    documents=chunks,
    ids=[str(i) for i in range(len(chunks))]
)

#try some queries

query ="What is computer vision and uses?"

results =collection.query(
    query_texts=[query],
    n_results=3
)

context = "\n".join(results["documents"][0])
response = openai_client.chat.completions.create(
    model ="deepseek/deepseek-chat-v3-0324",
    messages=[
        {
            "role": "system",
            "content":
            """
            Answer using only the retrieved context.
            Quote or paraphase the context.
            Never introduce new facts that are not present in the context.
            if the answer cannot be fully answered from the context, say "I dont know based on the provided context".
            """

        },
        {
            "role": "user",
            "content": f""" 
            Context : {context}
            Question : {query}
            """
        }
    ]
)
# print(context)


answer = response.choices[0].message.content
print(f"Answer: {answer}")
