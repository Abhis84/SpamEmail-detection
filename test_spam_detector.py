import unittest

from text_utils import analyze_phishing, clean_text
from app import classify_email, load_artifacts, load_counts_from_history


class TestTextUtils(unittest.TestCase):
    def test_clean_text_preserves_signal_tokens(self):
        cleaned = clean_text("Win $5000 now! Visit https://example.com or mail a@b.com #123")
        self.assertIn("moneytoken", cleaned)
        self.assertIn("urltoken", cleaned)
        self.assertIn("emailtoken", cleaned)
        self.assertIn("numtoken", cleaned)

    def test_phishing_no_false_positives_on_substrings(self):
        detected, reasons = analyze_phishing("We walked along the embankment eating potpie.")
        self.assertFalse(detected)
        self.assertEqual(reasons, [])

    def test_phishing_detects_keywords_and_zero_width_obfuscation(self):
        detected, reasons = analyze_phishing(
            "Your b\u200bank account has been suspended. V\u200berify immediately."
        )
        self.assertTrue(detected)
        self.assertIn("bank", reasons)
        self.assertIn("verify", reasons)

    def test_phishing_detects_suspicious_urls(self):
        detected_ip, reasons_ip = analyze_phishing("Login at http://192.168.1.10/login")
        self.assertTrue(detected_ip)
        self.assertIn("IP-based URL", reasons_ip)

        detected_short, reasons_short = analyze_phishing("Reset at https://bit.ly/xyz123")
        self.assertTrue(detected_short)
        self.assertIn("shortened URL", reasons_short)


class TestAppClassification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.vectorizer = load_artifacts()

    def test_classify_spam_and_ham(self):
        spam_res = classify_email(
            "Congratulations! You won $5000 cash prize. Click now!",
            self.model,
            self.vectorizer,
        )
        self.assertEqual(spam_res["label"], "SPAM")
        self.assertTrue(spam_res["phishing"])

        ham_res = classify_email(
            "Meeting tomorrow at 10 AM in lab 3.",
            self.model,
            self.vectorizer,
        )
        self.assertEqual(ham_res["label"], "HAM")
        self.assertFalse(ham_res["phishing"])

    def test_history_counts_non_negative(self):
        spam, ham = load_counts_from_history()
        self.assertGreaterEqual(spam, 0)
        self.assertGreaterEqual(ham, 0)


if __name__ == "__main__":
    unittest.main()
