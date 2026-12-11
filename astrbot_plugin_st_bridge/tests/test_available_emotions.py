"""The emotions a character can be voiced with: one list for the ST macro, the mood and the sticker page.

GPT-SoVITS emotions are reference-audio folders (made by the console's "新情绪" upload), not manual profiles; a
character set up that way used to be told "neutral" only and never had its mood recorded (2026-12-11 report).
"""

import tempfile
import unittest
import wave
from pathlib import Path

from package_context import install_plugin_namespace

install_plugin_namespace()

from data.plugins.astrbot_plugin_st_bridge.st_bridge_core.console_server import _sticker_emotions
from data.plugins.astrbot_plugin_st_bridge.st_bridge_core.emotion_config import (
    active_character,
    available_emotions,
    default_config,
    default_emotion,
    select_tts_profile,
    validate_config,
)
from data.plugins.astrbot_plugin_st_bridge.st_bridge_core.st_injection import build_macros, configured_emotions


def write_wav(path: Path, seconds: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * int(16000 * seconds))
    return path


class Base(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.audio_dir = Path(directory.name) / "audio"
        self.root = self.audio_dir / "kotone"  # the model's default reference-audio root
        self.config = default_config()
        self.config["models"]["kotone"] = {"gpt_model_path": "a.ckpt", "sovits_model_path": "a.pth", "reference_audio_root": ""}
        # A character of the user's own, as the console makes it: no manual profile at all.
        self.config["characters"]["琴音1"] = {
            "name": "琴音1", "model_name": "kotone", "default_emotion": "无特殊感情",
            "nickname": "琴音1", "st_name": "琴音1", "emotions": {},
        }
        self.config["default_character"] = "琴音1"

    def gpt(self):
        self.config["tts"]["engine"] = "gpt_sovits"
        validate_config(self.config)

    def character(self):
        return self.config["characters"]["琴音1"]


class GptSovitsTests(Base):
    def setUp(self):
        super().setUp()
        self.gpt()
        write_wav(self.root / "惊讶" / "えっ、本当ですか.wav", 4)
        write_wav(self.root / "欣喜和感动" / "ありがとうございます.wav", 5)
        write_wav(self.root / "无特殊感情" / "こんにちは.wav", 4)
        write_wav(self.root / "全部标红" / "長すぎる.wav", 12)  # no usable audio
        (self.root / "空文件夹").mkdir()

    def test_folder_emotions_are_the_list(self):
        self.assertEqual(available_emotions(self.config, self.audio_dir), ["惊讶", "无特殊感情", "欣喜和感动"])

    def test_manual_profiles_with_a_reference_audio_follow_the_folders(self):
        self.character()["emotions"] = {
            "惊讶": {**default_emotion(), "top_k": 20},  # parameters only: already listed by its folder
            "生气": {**default_emotion(), "ref_audio_path": "D:/refs/angry.wav"},
            "傲娇": {**default_emotion(), "caption": "ツンとした口調。"},  # a style only: GPT-SoVITS cannot use it
        }
        self.assertEqual(available_emotions(self.config, self.audio_dir), ["惊讶", "无特殊感情", "欣喜和感动", "生气"])

    def test_the_macro_the_mood_and_the_sticker_page_use_the_same_list(self):
        expected = ["惊讶", "无特殊感情", "欣喜和感动"]
        macros = build_macros(self.config, track="owner", value=None, audio_dir=self.audio_dir)
        self.assertEqual(macros["emotions"], "、".join(expected))
        self.assertEqual(configured_emotions(self.config, self.audio_dir), expected)
        self.assertEqual(_sticker_emotions(self.config, self.audio_dir), expected)

    def test_no_usable_audio_falls_back_to_the_character_default_then_the_global_one(self):
        for folder in ("惊讶", "欣喜和感动", "无特殊感情"):
            for path in (self.root / folder).iterdir():
                path.unlink()
        self.assertEqual(available_emotions(self.config, self.audio_dir), ["无特殊感情"])
        self.character()["default_emotion"] = ""
        self.assertEqual(available_emotions(self.config, self.audio_dir), ["neutral"])
        self.config["default_emotion"] = ""
        self.assertEqual(available_emotions(self.config, self.audio_dir), [])

    def test_a_character_without_a_model_has_no_folders(self):
        self.character()["model_name"] = ""
        self.assertEqual(available_emotions(self.config, self.audio_dir), ["无特殊感情"])

    def test_a_style_only_profile_is_skipped_by_the_voice(self):
        self.character()["emotions"] = {"傲娇": {**default_emotion(), "caption": "ツンとした口調。", "emoji": "😤"}}
        selection = select_tts_profile(self.config, "傲娇", default_audio_dir=self.audio_dir, engine="gpt_sovits")
        self.assertEqual((selection.emotion, selection.source, selection.reason), ("无特殊感情", "directory", "MissingAudio"))
        # Irodori can use the style, as before.
        selection = select_tts_profile(self.config, "傲娇", default_audio_dir=self.audio_dir, engine="irodori")
        self.assertEqual((selection.emotion, selection.source, selection.reason), ("傲娇", "style", None))

    def test_a_folder_emotion_is_voiced(self):
        selection = select_tts_profile(self.config, "欣喜和感动", default_audio_dir=self.audio_dir, engine="gpt_sovits")
        self.assertEqual((selection.emotion, selection.source, selection.reason), ("欣喜和感动", "directory", None))


class IrodoriTests(Base):
    def test_profiles_with_a_caption_or_an_emoji_are_the_list(self):
        self.character()["emotions"] = {
            "开心": {**default_emotion(), "caption": "嬉しそうに。"},
            "害羞": {**default_emotion(), "emoji": "🫣"},
            "空白": default_emotion(),  # neither: the voice would fall back anyway
            "只有空格": {**default_emotion(), "caption": "   "},
        }
        write_wav(self.root / "惊讶" / "えっ.wav", 4)  # folders are the GPT-SoVITS way
        self.assertEqual(available_emotions(self.config, self.audio_dir), ["开心", "害羞"])

    def test_the_default_character_keeps_its_nine_emotions(self):
        self.config["default_character"] = "琴音"
        self.assertEqual(
            available_emotions(self.config, self.audio_dir),
            ["无感情", "开心", "激动", "害羞", "惊讶", "疑惑", "认真", "生气", "伤心"],
        )

    def test_nothing_styled_falls_back_to_the_character_default(self):
        self.assertEqual(available_emotions(self.config, self.audio_dir), ["无特殊感情"])


class ActiveCharacterTests(Base):
    def test_the_default_character_else_the_first_one(self):
        self.assertEqual(active_character(self.config)[0], "琴音1")
        for name in ("", "不存在", None):
            with self.subTest(name=name):
                self.config["default_character"] = name
                self.assertEqual(active_character(self.config)[0], "琴音")

    def test_no_character(self):
        self.config["characters"] = {}
        self.assertIsNone(active_character(self.config))
        self.assertEqual(available_emotions(self.config, self.audio_dir), ["neutral"])

    def test_the_engine_comes_from_the_config_unless_given(self):
        write_wav(self.root / "惊讶" / "えっ.wav", 4)
        self.assertEqual(available_emotions(self.config, self.audio_dir, engine="gpt_sovits"), ["惊讶"])
        self.assertEqual(available_emotions(self.config, self.audio_dir), ["无特殊感情"])
        self.config["tts"]["engine"] = "something else"
        self.assertEqual(available_emotions(self.config, self.audio_dir), ["无特殊感情"])


if __name__ == "__main__":
    unittest.main()
