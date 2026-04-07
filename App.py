from flask import Flask, request, render_template
import PyPDF2
from transformers import pipeline

app = Flask(__name__)

# Load summarization model
summarizer = pipeline("summarization")

def extract_text_from_pdf(pdf_file):
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

@app.route("/", methods=["GET", "POST"])
def index():
    summary = ""
    
    if request.method == "POST":
        pdf = request.files["pdf"]
        
        if pdf:
            text = extract_text_from_pdf(pdf)
            
            # Limit text size (important)
            text = text[:1000]
            
            result = summarizer(text, max_length=150, min_length=50, do_sample=False)
            summary = result[0]['summary_text']
    
    return render_template("index.html", summary=summary)

if __name__ == "__main__":
    app.run(debug=True)
