"""filename_for must give different pages different file names (CDC serves every page as .../index.html)."""
from src.ingestion.fetch_sources import filename_for


def test_index_pages_in_different_folders_get_different_names():
    a = filename_for("https://www.cdc.gov/flu/treatment/index.html", "text/html")
    b = filename_for("https://www.cdc.gov/diabetes/treatment/index.html", "text/html")
    assert a != b and a == "flu_treatment_index.html"


def test_ordinary_names_are_unchanged():
    assert filename_for("https://www.who.int/x/diabetes", "text/html") == "diabetes.html"
    assert filename_for("https://nin.res.in/dietaryguidelines/pdfjs/locale/DGI_2024.pdf", "application/pdf") == "DGI_2024.pdf"


def test_a_site_root_index_still_works():
    assert filename_for("https://example.org/index.html", "text/html") == "index.html"
    assert filename_for("https://example.org/", "text/html") == "index.html"
