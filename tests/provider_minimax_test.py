import io
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

import astrbot_plugin_tts_emotion_router.core  # noqa: E402, F401
from astrbot_plugin_tts_emotion_router.tts.provider_minimax import (  # noqa: E402
    MiniMaxTTS,
)


class _FakeResponse:
    status = 200
    headers = {"Content-Type": "audio/wav"}

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False

    async def read(self):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16000)
            output.writeframes(b"\x01\x00" * 1920)
        return buffer.getvalue()


class _FakeSession:
    closed = False

    def __init__(self):
        self.posts = []

    def post(self, url, *, headers, json, proxy):
        self.posts.append(json)
        return _FakeResponse()

    async def close(self):
        self.closed = True


class MiniMaxEmotionTests(unittest.IsolatedAsyncioTestCase):
    def _client(self, model="speech-2.8-hd"):
        return MiniMaxTTS(
            "https://api.minimaxi.com/v1/t2a_v2",
            "test-key",
            model,
            voice_id="test-voice",
            fmt="wav",
            max_retries=0,
        )

    def _payload(self, emotion, model="speech-2.8-hd"):
        return self._client(model)._build_sync_http_payload(
            "Emotion regression test.",
            voice="test-voice",
            speed=1.0,
            emotion=emotion,
        )

    def test_router_labels_are_translated(self):
        for source, expected in {
            "neutral": "calm",
            "fear": "fearful",
            "surprise": "surprised",
            " NEUTRAL ": "calm",
        }.items():
            with self.subTest(source=source):
                payload = self._payload(source)
                self.assertEqual(payload["voice_setting"]["emotion"], expected)
                self.assertEqual(payload["voice_setting"]["voice_id"], "test-voice")
                self.assertEqual(payload["text"], "Emotion regression test.")

    def test_minimax_emotions_are_preserved(self):
        for emotion in (
            "happy", "sad", "angry", "fearful", "disgusted", "surprised", "calm",
        ):
            with self.subTest(emotion=emotion):
                self.assertEqual(
                    self._payload(emotion)["voice_setting"]["emotion"], emotion,
                )

    def test_unsupported_router_labels_use_automatic_emotion(self):
        for emotion in (
            "excited", "wronged", "cold", "melancholy", "gratified",
            "helpless", "guilty", "relieved", "jealous", "weary",
            "anxious", "affectionate", "sing", "unknown", "",
        ):
            with self.subTest(emotion=emotion):
                self.assertNotIn("emotion", self._payload(emotion)["voice_setting"])

    def test_model_specific_emotions_are_not_sent_to_speech_28(self):
        for emotion in ("fluent", "whisper"):
            for model in ("speech-2.8-hd", "speech-2.8-turbo"):
                with self.subTest(emotion=emotion, model=model):
                    self.assertNotIn(
                        "emotion", self._payload(emotion, model)["voice_setting"],
                    )
            for model in ("speech-2.6-hd", "speech-2.6-turbo"):
                with self.subTest(emotion=emotion, model=model):
                    self.assertEqual(
                        self._payload(emotion, model)["voice_setting"]["emotion"],
                        emotion,
                    )

    async def test_synth_sends_only_compatible_emotion_parameters(self):
        session = _FakeSession()
        client = self._client()
        client._session = session
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                for emotion, expected in (
                    ("neutral", "calm"),
                    ("fear", "fearful"),
                    ("surprise", "surprised"),
                    ("affectionate", None),
                ):
                    with self.subTest(emotion=emotion):
                        audio = await client.synth(
                            "Emotion regression test.",
                            "test-voice",
                            Path(temp_dir),
                            emotion=emotion,
                        )
                        self.assertIsNotNone(audio)
                        setting = session.posts[-1]["voice_setting"]
                        if expected is None:
                            self.assertNotIn("emotion", setting)
                        else:
                            self.assertEqual(setting["emotion"], expected)
        finally:
            await client.close()


if __name__ == "__main__":
    unittest.main()
