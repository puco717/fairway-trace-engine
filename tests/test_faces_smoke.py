"""Synthetic end-to-end smoke: TTS voice + sample face images (NOT real golfers)."""
import os, sys, tempfile, unittest, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

ROOT = os.path.join(os.path.dirname(__file__), "..")
SAMPLES = os.path.join(ROOT, "data", "samples")
PLAYER1_VID = os.path.join(SAMPLES, "setup_player1_face.mp4")
PLAYER1_WAV = os.path.join(SAMPLES, "setup_player1.wav")
SAM_VID = os.path.join(SAMPLES, "setup_sam_face.mp4")
SAM_WAV = os.path.join(SAMPLES, "setup_sam.wav")


def _have_assets():
    return all(os.path.isfile(p) for p in (PLAYER1_VID, PLAYER1_WAV, SAM_VID, SAM_WAV))


@unittest.skipUnless(_have_assets(), "synthetic sample assets missing")
class TestSyntheticSmoke(unittest.TestCase):
    """Clearly synthetic: OpenCV sample faces + gTTS audio. Not real round footage."""

    def test_enroll_recognize_credit_restart(self):
        from fairway.face_id import FaceID
        from fairway.round_session import new_session, RoundSession, UNASSIGNED
        from fairway.golfer_setup import enroll_golfer
        from fairway.shot_credit import ShotCreditor
        from fairway.faces_play import FacesRuntime
        from fairway.face_id import FaceTracker
        import cv2

        fid = FaceID()
        if not fid.available:
            self.skipTest(fid.error)

        with tempfile.TemporaryDirectory() as td:
            rs = new_session(td, name="smoke-synthetic")
            player1 = enroll_golfer(rs, fid, PLAYER1_VID, wav_path=PLAYER1_WAV)
            self.assertEqual(player1.name.lower(), "jordan")
            self.assertEqual(player1.player_num, 1)
            sam = enroll_golfer(rs, fid, SAM_VID, wav_path=SAM_WAV)
            self.assertEqual(sam.name.lower(), "sam")
            self.assertEqual(sam.player_num, 2)
            # handicap twelve spoken on Sam's clip (nice-to-have)
            # vosk may or may not catch it — don't assert if missed
            self.assertEqual(len(rs.golfers), 2)

            # recognize player 1 face frame
            img = cv2.imread(os.path.join(SAMPLES, "lena.png"))
            hits = fid.detect(img)
            self.assertTrue(hits)
            gid, score = fid.match(hits[0].embedding, rs.gallery())
            self.assertEqual(gid, player1.id)

            # recognize Sam (messi sample)
            img2 = cv2.imread(os.path.join(SAMPLES, "face_obama.jpg"))
            hits2 = fid.detect(img2)
            self.assertTrue(hits2)
            gid2, score2 = fid.match(hits2[0].embedding, rs.gallery())
            self.assertEqual(gid2, sam.id)

            # shot credit: Sam hits twice in a row
            creditor = ShotCreditor()
            rt = FacesRuntime(session=rs, face_id=fid,
                              tracker=FaceTracker(fid, gallery_fn=rs.gallery, stride=1),
                              creditor=creditor)
            rt.begin_recording()
            rt.creditor.note_face(sam.id, 10)
            self.assertEqual(rt.credit_impact(50), sam.id)
            # same golfer again before next impact
            rt.creditor.note_face(sam.id, 60)
            self.assertEqual(rt.credit_impact(90), sam.id)

            # recording restart clears
            rt.begin_recording()
            self.assertIsNone(rs.current_golfer_id)
            self.assertEqual(rt.credit_impact(20), UNASSIGNED)

            # persistence
            rs.save()
            rs2 = RoundSession.load(rs.session_dir)
            self.assertEqual(len(rs2.golfers), 2)
            self.assertIsNone(rs2.current_golfer_id)


if __name__ == "__main__":
    unittest.main()
