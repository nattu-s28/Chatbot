from flask import Flask, render_template, request, jsonify
import pandas as pd
import google.generativeai as genai
from dotenv import load_dotenv
import os

# Load .env
load_dotenv()

app = Flask(__name__)

# ----------------------------
# Gemini Setup
# ----------------------------
# Ensure your .env file has GOOGLE_API_KEY=your_key_here
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
model = genai.GenerativeModel("gemini-2.5-flash")

# ----------------------------
# Load CSV
# ----------------------------
try:
    df = pd.read_csv("qa_data (1).csv")
    # Convert CSV to text context
    context_text = ""
    for _, row in df.iterrows():
        context_text += f"Q: {row['question']}\nA: {row['answer']}\n\n"
except FileNotFoundError:
    context_text = "No data found."
    print("Error: 'qa_data (1).csv' not found. Please check the file path.")

# ----------------------------
# Gemini Q&A Function
# ----------------------------
def ask_gemini(query):
    prompt = f"""
You are a Q&A assistant.
Answer ONLY using the context below.
If the answer is not present in the context, say: "I cannot answer this based on the available data."

Context:
{context_text}

Question: {query}
"""
    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return "Sorry, I encountered an error connecting to the AI."

# ----------------------------
# Flask Routes
# ----------------------------

# Route 1: Serve the Frontend HTML
@app.route("/")
def home():
    return render_template("index.html")

# Route 2: API Endpoint for the Chatbot (JSON)
@app.route("/ask", methods=["POST"])
def ask():
    # Get JSON data from the frontend
    data = request.get_json()
    query = data.get("query")
    
    if not query:
        return jsonify({"answer": "Please enter a valid question."}), 400

    # Get answer from Gemini
    answer = ask_gemini(query)
    
    # Return answer as JSON
    return jsonify({"answer": answer})

# ----------------------------
# Run App
# ----------------------------
if __name__ == "__main__":
    app.run()