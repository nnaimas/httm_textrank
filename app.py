from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from textrank import textrank_summarize

app = Flask(__name__)
CORS(app)

@app.route("/summarize", methods=["POST"])
def summarize():
    try:
        data = request.get_json()
        text = data.get("text", "")
        num_sentences = int(data.get("num_sentences", 3))

        if not text.strip():
            return jsonify({"error": "Vui lòng nhập văn bản"}), 400

        summary = textrank_summarize(text, num_sentences)
        return jsonify({"summary": summary})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
