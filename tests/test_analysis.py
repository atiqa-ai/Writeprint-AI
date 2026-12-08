"""Unit tests using synthetic fixtures; do not imply validation on real texts."""
import io
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from writeprint_analysis import analyze_text, extract_file_text, load_models, text_statistics


class FrontendLogicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ai_texts = [
            "Artificial intelligence systems generate structured analysis across digital organizations.",
            "Machine learning algorithms optimize automated workflows with systematic information.",
            "Generated explanations summarize the international technology marketplace efficiently.",
            "Yesterday my friend and I fixed a broken laptop in the campus library.",
            "Last weekend I visited my grandmother and learned an old family recipe.",
            "I spent the afternoon reading a book and drinking coffee with my sister.",
        ]
        ai_labels = ["AI", "AI", "AI", "Human", "Human", "Human"]
        author_texts = [
            "The business economy market rose as stock prices rallied today.",
            "Traders saw market sales continue across major financial institutions.",
            "The software engineering team released a new programming platform.",
            "The technology industry creates software tools for internet systems.",
            "The football team won its match after dramatic overtime play.",
            "The sports league announced another game for the championship team.",
        ]
        author_labels = ["ReporterAlpha", "ReporterAlpha", "ReporterBeta", "ReporterBeta", "ReporterGamma", "ReporterGamma"]
        cls.detector = Pipeline([('tfidf', TfidfVectorizer()), ('clf',LinearSVC())]).fit(ai_texts,ai_labels)
        cls.author = Pipeline([('tfidf',TfidfVectorizer()),('clf',LinearSVC())]).fit(author_texts,author_labels)

    def test_one_text_powers_both_predictions(self):
        result = analyze_text("I spent the afternoon reading a book with my sister in the library.",self.detector,self.author)
        self.assertIn(result['detector']['label'], ['Human','AI'])
        self.assertEqual(len(result['authors']['rankings']),3)
        self.assertEqual(result['statistics']['word_count'],13)

    def test_author_matches_present_for_ai_result(self):
        result = analyze_text("Artificial intelligence systems generate structured analysis across digital organizations.",self.detector,self.author)
        self.assertEqual(result['detector']['label'],'AI')
        self.assertEqual(len(result['authors']['rankings']),3)
        self.assertTrue(any('resemblance' in note for note in result['notes']))

    def test_scores_sorted_and_have_signed_semantics(self):
        r = analyze_text("The technology industry builds new programming platforms for markets.",self.detector,self.author)
        s = [entry['score'] for entry in r['authors']['rankings']]
        self.assertEqual(s,sorted(s,reverse=True))
        for entry in r['authors']['rankings']:
            self.assertEqual(entry['sign'],'Positive' if entry['score']>=0 else 'Negative')

    def test_binary_margins_opposite(self):
        r = analyze_text("The company builds intelligent systems that generate digital content.",self.detector,self.author)
        margins=r['detector']['margins']
        self.assertAlmostEqual(margins['AI'],-margins['Human'],places=5)

    def test_input_validation(self):
        with self.assertRaisesRegex(ValueError, '20 characters'):
            analyze_text('short',self.detector,self.author)

    def test_statistics(self):
        r=text_statistics('Cats chase birds. Birds fly above the trees!')
        self.assertEqual(r['sentence_count'],2)
        self.assertEqual(r['word_count'],8)
        self.assertIn('vocabulary_diversity',r)

    def test_utf8_text_file(self):
        self.assertEqual(extract_file_text('sample.txt', 'Hello café'.encode('utf-8')),'Hello café')
        self.assertEqual(extract_file_text('sample.md', b'## Hello'),'## Hello')

    def test_invalid_files(self):
        for name,data in [('demo.exe',b'evil'),('empty.txt',b''),('bad.txt',b'\xff')]:
            with self.assertRaises(ValueError):
                extract_file_text(name,data)

    def test_docx_extraction(self):
        from docx import Document
        doc=Document()
        doc.add_paragraph('Original research paragraph.')
        buffer=io.BytesIO();doc.save(buffer)
        self.assertIn('research',extract_file_text('sample.docx',buffer.getvalue()))

    def test_model_roundtrip(self):
        with tempfile.TemporaryDirectory() as dirname:
            directory=Path(dirname)
            joblib.dump(self.detector,directory/'ai_detector.joblib')
            joblib.dump(self.author,directory/'author_identifier.joblib')
            d,a=load_models(directory)
            self.assertEqual(d.classes_.tolist(),self.detector.classes_.tolist())
            self.assertEqual(a.classes_.tolist(),self.author.classes_.tolist())


if __name__ == '__main__':
    unittest.main()
