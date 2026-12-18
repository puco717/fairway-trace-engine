import os, sys, tempfile, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fairway.round_session import RoundSession, new_session, UNASSIGNED


class TestSessionPersistence(unittest.TestCase):
    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            rs = new_session(td, name="test-round")
            emb = np.random.randn(128).astype(np.float32)
            emb /= np.linalg.norm(emb)
            g = rs.add_golfer(1, "Jordan", embedding=emb, handicap=12)
            rs.begin_recording(video_path="a.mp4")
            rs.note_face(g.id, frame_idx=10)
            self.assertEqual(rs.current_golfer_id, g.id)
            rs.credit_shot(g.id, frame_idx=50)
            rs.end_recording()
            rs.save()
            # current cleared on end
            self.assertIsNone(rs.current_golfer_id)

            rs2 = RoundSession.load(rs.session_dir)
            self.assertEqual(rs2.session_id, rs.session_id)
            self.assertEqual(len(rs2.golfers), 1)
            g2 = rs2.golfer_by_num(1)
            self.assertEqual(g2.name, "Jordan")
            self.assertEqual(g2.handicap, 12.0)
            self.assertEqual(len(rs2.gallery()), 1)
            self.assertIsNone(rs2.current_golfer_id)  # not persisted
            np.testing.assert_allclose(rs2.gallery()[0][1], emb, atol=1e-5)
            self.assertEqual(len(rs2.recordings), 1)
            self.assertEqual(len(rs2.shots), 1)


class TestRecordingRestart(unittest.TestCase):
    def test_begin_recording_clears_current(self):
        with tempfile.TemporaryDirectory() as td:
            rs = new_session(td)
            g = rs.add_golfer(1, "Jordan", embedding=np.ones(128, np.float32))
            rs.begin_recording()
            rs.note_face(g.id, 5)
            self.assertEqual(rs.current_golfer_id, g.id)
            rs.begin_recording()  # restart
            self.assertIsNone(rs.current_golfer_id)


if __name__ == "__main__":
    unittest.main()
