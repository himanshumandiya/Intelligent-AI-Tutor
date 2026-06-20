import pdfplumber
import requests
import pandas as pd
import joblib

class DocumentProcessor:

    def __init__(self, pdf_path):

        self.pdf_path = "pdf_files.pdf"

    def read_pdf(self, pdf_file):

        text_content = ""

        with pdfplumber.open(pdf_file) as pdf:

            for page in pdf.pages:

                text = page.extract_text()

                if text:
                    text_content += text + "\n"

        return text_content

    def create_embedding(self, text_list):

        response = requests.post(
            "http://localhost:11434/api/embed",
            json={
                "model": "bge-m3",
                "input": text_list
            }
        )

        return response.json()["embeddings"]

    def split_text(self, text, chunk_size=500):

        words = text.split()

        chunks = []

        for i in range(0, len(words), chunk_size):

            chunk = " ".join(words[i:i + chunk_size])

            chunks.append(chunk)

        return chunks

    def process_document(self):

        all_chunks = []

        chunk_id = 0

        print(f"\nProcessing PDF: {self.pdf_path}")

        text = self.read_pdf(self.pdf_path)

        chunks = self.split_text(text)

        print(f"Total Chunks: {len(chunks)}")

        embeddings = self.create_embedding(chunks)

        for i, chunk in enumerate(chunks):

            all_chunks.append({
                "chunk_id": chunk_id,
                "source": self.pdf_path,
                "text": chunk,
                "embedding": embeddings[i]
            })

            chunk_id += 1

        df = pd.DataFrame(all_chunks)

        joblib.dump(df, "embeddings.joblib")

        print("\nEmbeddings saved successfully.")
