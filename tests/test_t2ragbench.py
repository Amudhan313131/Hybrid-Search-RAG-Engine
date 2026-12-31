import json

from hybridsearch.rag.t2ragbench import load_questions


def test_questions_point_to_a_file_named_after_company_and_year(tmp_path):
    row = {
        "id": "finqa_dev_0",
        "question": "What was Visa's revenue in 2008?",
        "program_answer": "6.3",
        "context": "revenue 6.3",
        "company_name": "Interpublic Group of Companies (The)",
        "report_year": "2008",
        "page_number": "17",
    }
    (tmp_path / "dev.jsonl").write_text(
        json.dumps(row) + "\n" + json.dumps(row | {"question": ""}) + "\n"
    )
    [question] = load_questions(tmp_path, "dev")
    assert question.doc_id == "Interpublic_Group_of_Companies_The_2008_page_17"
    assert [(e.doc_id, e.page) for e in question.evidence] == [(question.doc_id, 0)]
