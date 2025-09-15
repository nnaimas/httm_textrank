import re
import numpy as np
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer

# Hàm tách câu cơ bản cho tiếng Việt
def sentence_tokenize(text):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]

# Thuật toán TextRank tóm tắt văn bản
def textrank_summarize(text, num_sentences=3):
    sentences = sentence_tokenize(text)
    if len(sentences) <= num_sentences:
        return text

    # Tính TF-IDF cho các câu
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(sentences)
    sim_matrix = (X * X.T).toarray()

    # Xây đồ thị từ ma trận similarity
    nx_graph = nx.from_numpy_array(sim_matrix)
    scores = nx.pagerank(nx_graph)

    # Xếp hạng các câu
    ranked_sentences = sorted(
        ((scores[i], s) for i, s in enumerate(sentences)),
        reverse=True
    )

    # Chọn ra num_sentences câu quan trọng nhất
    summary = " ".join([s for _, s in ranked_sentences[:num_sentences]])
    return summary

# Test nhanh
if __name__ == "__main__":
    text = """Trí tuệ nhân tạo đang phát triển mạnh mẽ tại Việt Nam.
    Nhiều công ty khởi nghiệp ứng dụng AI trong các lĩnh vực như y tế, giáo dục và thương mại điện tử.
    Chính phủ cũng có nhiều chính sách hỗ trợ để thúc đẩy nghiên cứu và phát triển AI.
    Tuy nhiên, nguồn nhân lực chất lượng cao vẫn còn hạn chế."""

    print("Tóm tắt:", textrank_summarize(text, num_sentences=2))
