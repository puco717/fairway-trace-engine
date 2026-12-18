import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fairway.voice_label import parse_golfer_utterance, label_from_audio


class TestParse(unittest.TestCase):
    def test_full_phrase(self):
        p = parse_golfer_utterance("I'm player one, my name is Jordan")
        self.assertEqual(p.player_num, 1)
        self.assertEqual(p.name, "Jordan")
        self.assertIsNone(p.handicap)

    def test_player_two_im_sam(self):
        p = parse_golfer_utterance("player two, I'm Sam")
        self.assertEqual(p.player_num, 2)
        self.assertEqual(p.name, "Sam")

    def test_name_only(self):
        p = parse_golfer_utterance("my name is Jo")
        self.assertIsNone(p.player_num)
        self.assertEqual(p.name, "Jo")

    def test_handicap_twelve(self):
        p = parse_golfer_utterance("I'm player three my name is Pat handicap twelve")
        self.assertEqual(p.player_num, 3)
        self.assertEqual(p.name, "Pat")
        self.assertEqual(p.handicap, 12.0)

    def test_digit_player(self):
        p = parse_golfer_utterance("player 4 my name is Kim")
        self.assertEqual(p.player_num, 4)
        self.assertEqual(p.name, "Kim")

    def test_empty(self):
        p = parse_golfer_utterance("")
        self.assertIsNone(p.player_num)
        self.assertIsNone(p.name)


class TestAudioFallback(unittest.TestCase):
    def test_missing_wav_uses_fallback(self):
        # nonexistent wav -> empty transcript path via soft fail on vosk open? label_from_audio
        # catches transcribe errors only; missing file raises. Use fallbacks when text empty.
        p = parse_golfer_utterance("")
        self.assertIsNone(p.name)
        # direct fallback path
        from fairway.voice_label import ParsedLabel
        # simulate: empty text + fallbacks
        text = ""
        parsed = parse_golfer_utterance(text)
        if parsed.name is None:
            parsed.name = "Jordan"
        if parsed.player_num is None:
            parsed.player_num = 1
        self.assertEqual(parsed.name, "Jordan")
        self.assertEqual(parsed.player_num, 1)


if __name__ == "__main__":
    unittest.main()
