import json

with open("reports/partD_rag_answers.json", encoding="utf-8") as f:
    data = json.load(f)

print("Selected threshold:", data["selected_threshold"])
print("Answer method:", data["answer_method"])
print("=" * 100)

for x in data["results"]:
    if x["type"] == "golden":
        print("Q", x["question_number"])
        print("Expected:", x.get("expected_doc_id"))
        print("Retrieved:", x.get("doc_id"))
        print("Accepted:", x["accepted"])
        print("Similarity:", round(x["similarity"], 3))
        print("Question:", x["question"])
        print("Answer:", x["answer"])
        print("-" * 100)
