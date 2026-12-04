import os
import sys
import types
import unittest
from unittest.mock import patch, MagicMock

# Add the backend directory to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'backend')))

# Stub google.genai if not installed in the current environment so api.py can be imported in unit tests
try:
    from google import genai as _genai  # noqa: F401
except ImportError:
    google_mod = sys.modules.get("google") or types.ModuleType("google")
    genai_mod = types.ModuleType("google.genai")
    genai_types_mod = types.ModuleType("google.genai.types")
    genai_mod.types = genai_types_mod
    google_mod.genai = genai_mod
    sys.modules["google"] = google_mod
    sys.modules["google.genai"] = genai_mod
    sys.modules["google.genai.types"] = genai_types_mod

for _opt_mod, _attrs in (
    ("pdf2image", {"convert_from_path": lambda *a, **kw: []}),
    ("pytesseract", {}),
):
    try:
        __import__(_opt_mod)
    except ImportError:
        _stub = types.ModuleType(_opt_mod)
        for _k, _v in _attrs.items():
            setattr(_stub, _k, _v)
        sys.modules[_opt_mod] = _stub

from src.plagiarism_checker import (
    _fix_concatenated_text,
    analyze_plagiarism,
    analyze_section,
    categorize_similarity,
    extract_sections,
    similarity_percent,
)


class TestPlagiarismChecker(unittest.TestCase):

    def test_similarity_percent(self):
        text = "Deep neural networks for academic paper bias detection and plagiarism analysis"
        self.assertAlmostEqual(similarity_percent(text, text), 100.0, places=2)
        self.assertEqual(similarity_percent("", text), 0.0)
        self.assertEqual(similarity_percent("quantum entanglement", "banana smoothie"), 0.0)

    def test_categorize_similarity(self):
        self.assertEqual(categorize_similarity(0.0), "Low similarity")
        self.assertEqual(categorize_similarity(10.0), "Low similarity")
        self.assertEqual(categorize_similarity(15.5), "Moderate similarity")
        self.assertEqual(categorize_similarity(25.0), "Moderate similarity")
        self.assertIn("High similarity", categorize_similarity(42.0))

    def test_fix_concatenated_text(self):
        self.assertEqual(_fix_concatenated_text("deepFake"), "deep Fake")
        self.assertEqual(_fix_concatenated_text("model2test"), "model 2 test")

    def test_extract_sections(self):
        sample_paper = """
        Attention Is All You Need for Bias Detection

        Abstract
        We propose a novel transformer-based framework for detecting academic bias in peer-reviewed manuscripts.
        Our method achieves strong performance across multiple datasets.

        1. Methodology
        We collected 1,200 open-access papers from arXiv and annotated them for six types of bias.
        Each section was vectorized using TF-IDF and evaluated with a hybrid classifier.

        2. Conclusions
        Experimental results demonstrate that automated bias screening improves review consistency.
        Future work will expand to multilingual corpora.
        """
        sections = extract_sections(sample_paper)
        self.assertIn("Title", sections)
        self.assertIn("Abstract", sections)
        self.assertIn("Methodology", sections)
        self.assertIn("Conclusions", sections)
        self.assertIn("transformer-based framework", sections["Abstract"])
        self.assertIn("1,200 open-access papers", sections["Methodology"])
        self.assertIn("multilingual corpora", sections["Conclusions"])

    def test_analyze_section_early_exit(self):
        result = analyze_section("Too short")
        self.assertEqual(result["best_similarity_percent"], 0.0)
        self.assertEqual(result["category"], "Low similarity")
        self.assertEqual(result["matches"], [])

    @patch("src.plagiarism_checker.search_related_papers")
    def test_analyze_section_ranks_matches(self, mock_search):
        section_text = (
            "We propose a novel transformer-based framework for detecting academic bias "
            "in peer-reviewed manuscripts using TF-IDF and cosine similarity."
        )
        mock_search.return_value = [
            {
                "title": "Unrelated Cooking Recipe",
                "abstract": "How to bake sourdough bread with wild yeast.",
                "url": "https://example.com/1",
            },
            {
                "title": "Transformer Framework for Academic Bias Detection",
                "abstract": "A transformer-based framework for detecting academic bias in manuscripts using TF-IDF.",
                "url": "https://example.com/2",
            },
        ]
        result = analyze_section(section_text, top_k=2)
        self.assertGreater(result["best_similarity_percent"], 25.0)
        self.assertEqual(len(result["matches"]), 2)
        self.assertEqual(
            result["matches"][0]["title"],
            "Transformer Framework for Academic Bias Detection",
        )

    @patch("src.plagiarism_checker.search_related_papers")
    def test_analyze_plagiarism_weighted_overall(self, mock_search):
        mock_search.return_value = [
            {
                "title": "Sample Study on Machine Learning",
                "abstract": "We evaluate machine learning models on benchmark datasets with cross validation.",
                "url": "https://example.com/paper",
            }
        ]
        sections = {
            "Title": "Sample Study on Machine Learning",
            "Abstract": "We evaluate machine learning models on benchmark datasets with cross validation and statistical testing.",
            "Methodology": "We evaluate machine learning models on benchmark datasets with cross validation and hyperparameter tuning.",
            "Conclusions": "Our evaluation shows consistent gains across all tested benchmarks.",
        }
        report = analyze_plagiarism("", sections=sections)
        self.assertIn("overall_percent", report)
        self.assertIn("overall_category", report)
        self.assertEqual(set(report["sections"].keys()), {"Title", "Abstract", "Methodology", "Conclusions"})
        for name, data in report["sections"].items():
            self.assertEqual(data["text"], sections[name])

        # Verify weighted formula: 0.05*Title + 0.45*Abstract + 0.45*Methodology + 0.05*Conclusions
        expected = round(
            0.05 * report["sections"]["Title"]["best_similarity_percent"]
            + 0.45 * report["sections"]["Abstract"]["best_similarity_percent"]
            + 0.45 * report["sections"]["Methodology"]["best_similarity_percent"]
            + 0.05 * report["sections"]["Conclusions"]["best_similarity_percent"],
            2,
        )
        self.assertAlmostEqual(report["overall_percent"], expected, places=2)


class TestAPI(unittest.TestCase):

    def test_root_and_health_endpoints(self):
        import asyncio
        import api as api_module

        root_body = asyncio.run(api_module.root())
        self.assertEqual(root_body["status"], "running")
        self.assertIn("endpoints", root_body)

        health_body = asyncio.run(api_module.health())
        self.assertEqual(health_body, {"status": "ok"})

    @patch("api.bias_analyzer")
    @patch("api.analyze_plagiarism")
    @patch("api.extract_sections")
    @patch("api.extract_pdf_text_from_bytes")
    def test_analyze_endpoint_success(
        self,
        mock_extract_pdf,
        mock_extract_sections,
        mock_analyze_plagiarism,
        mock_bias_analyzer,
    ):
        import asyncio
        from unittest.mock import AsyncMock
        import api as api_module

        mock_extract_pdf.return_value = "A" * 400
        mock_extract_sections.return_value = {
            "Title": "Test Title",
            "Abstract": "Test Abstract content",
            "Methodology": "Test Methodology content",
            "Conclusions": "Test Conclusions content",
        }
        mock_analyze_plagiarism.return_value = {
            "overall_percent": 12.5,
            "overall_category": "Moderate similarity",
            "sections": {},
        }
        mock_bias_result = MagicMock()
        mock_bias_analyzer.analyze_paper_sections.return_value = mock_bias_result

        mock_file = MagicMock()
        mock_file.read = AsyncMock(return_value=b"%PDF-1.4 dummy")

        with patch("api.result_to_dict", return_value={"overall_bias": "Low", "biases": []}):
            body = asyncio.run(api_module.analyze(file=mock_file))

        self.assertEqual(body["plagiarism"]["overall_percent"], 12.5)
        self.assertEqual(body["bias_analysis"]["overall_bias"], "Low")


if __name__ == "__main__":
    unittest.main()
