import pymupdf

from tools import file_tools


def create_pdf(path, page_texts):
    document = pymupdf.open()
    for text in page_texts:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
    document.save(path)
    document.close()


def test_read_pdf_returns_first_five_pages_and_next_range(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(file_tools, "WORKSPACE_ROOT", tmp_path)
    create_pdf(
        tmp_path / "paper.pdf",
        [f"content page {page}" for page in range(1, 8)],
    )

    result = file_tools.read_pdf.invoke({"path": "paper.pdf"})

    assert "Total pages: 7" in result
    assert "Returned: pages 1-5" in result
    assert "Content truncated: yes" in result
    assert "Suggested next range: 6-7" in result
    assert "content page 5" in result
    assert "content page 6" not in result


def test_read_pdf_supports_explicit_page_range(tmp_path, monkeypatch):
    monkeypatch.setattr(file_tools, "WORKSPACE_ROOT", tmp_path)
    create_pdf(
        tmp_path / "paper.pdf",
        [f"content page {page}" for page in range(1, 8)],
    )

    result = file_tools.read_pdf.invoke(
        {"path": "paper.pdf", "start_page": 6, "end_page": 7}
    )

    assert "Returned: pages 6-7" in result
    assert "Suggested next range: none" in result
    assert "content page 5" not in result
    assert "content page 6" in result
    assert "content page 7" in result


def test_search_pdf_returns_matching_page_numbers(tmp_path, monkeypatch):
    monkeypatch.setattr(file_tools, "WORKSPACE_ROOT", tmp_path)
    create_pdf(
        tmp_path / "paper.pdf",
        [
            "ordinary introduction",
            "Variational Mode Extraction method",
            "ordinary conclusion",
            "VME improves the decomposition result",
        ],
    )

    result = file_tools.search_pdf.invoke(
        {"path": "paper.pdf", "query": "VME"}
    )

    assert "Page 2:" not in result
    assert "Page 4:" in result
    assert "decomposition result" in result


def test_pdf_tools_validate_page_range_and_query(tmp_path, monkeypatch):
    monkeypatch.setattr(file_tools, "WORKSPACE_ROOT", tmp_path)
    create_pdf(tmp_path / "paper.pdf", ["one page"])

    assert "start_page must be at least 1" in file_tools.read_pdf.invoke(
        {"path": "paper.pdf", "start_page": 0}
    )
    assert "end_page must be greater" in file_tools.read_pdf.invoke(
        {"path": "paper.pdf", "start_page": 2, "end_page": 1}
    )
    assert "query must not be empty" in file_tools.search_pdf.invoke(
        {"path": "paper.pdf", "query": ""}
    )
