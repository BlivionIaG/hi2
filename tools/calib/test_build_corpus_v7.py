#!/usr/bin/env python3
"""Unit tests for secret redaction in build_corpus_v7.py."""
import unittest

from build_corpus_v7 import redact_secrets


class RedactSecretsTest(unittest.TestCase):
    def test_redacts_authorization_bearer_and_standalone_jwt(self) -> None:
        jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
        sample = (
            f"curl -H 'Authorization: Bearer {jwt}' https://api.example.com\n"
            "authorization: bearer short_tok_value; next=1\n"
            f"Header had bearer {jwt}\n"
            "The bearer of good news delivered a plain English sentence.\n"
        )
        redacted, hits = redact_secrets(sample)
        self.assertEqual(hits, 3)
        self.assertNotIn(jwt, redacted)
        self.assertNotIn("short_tok_value", redacted)
        self.assertIn("[REDACTED]", redacted)
        self.assertIn("The bearer of good news delivered a plain English sentence.", redacted)


if __name__ == "__main__":
    unittest.main()
