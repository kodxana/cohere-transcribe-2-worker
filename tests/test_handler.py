import base64
import unittest
from unittest.mock import patch


import handler as transcription_worker


class RunpodHandlerTest(unittest.TestCase):
    def test_bad_payload_cannot_reach_the_gpu(self):
        for value in (None, {}, "", "not base64", "A" * (4 * ((transcription_worker.MAX_AUDIO_BYTES + 2) // 3) + 1)):
            with self.subTest(kind=type(value), length=len(value) if isinstance(value, str) else None):
                with patch.object(transcription_worker, "transcribe") as process:
                    self.assertIn("error", transcription_worker.handler({"input": {"audio_base64": value}}))
                    process.assert_not_called()

    def test_returns_transcript_with_optional_word_timing(self):
        result = {"text": "Hello.", "words": [{"word": "Hello.", "start": 0.1, "end": 0.3}]}
        encoded = base64.b64encode(b"recording").decode("ascii")
        with patch.object(transcription_worker, "transcribe", return_value=result) as process:
            payload = {"audio_base64": encoded, "language": "en", "transcript_mode": "clean", "word_timestamps": True}
            self.assertEqual(transcription_worker.handler({"input": payload}), result)
            process.assert_called_once_with(b"recording", language="en", transcript_mode="clean", word_timestamps=True)

    def test_validates_transcription_options(self):
        for field in ({"language": "ru"}, {"transcript_mode": "translate"}, {"word_timestamps": "yes"}):
            with self.subTest(field=field), patch.object(transcription_worker, "transcribe") as process:
                payload = {"audio_base64": "YXVkaW8=", **field}
                self.assertIn("error", transcription_worker.handler({"input": payload}))
                process.assert_not_called()
