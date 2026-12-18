import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fairway.face_id import FaceID, FaceTracker, COSINE_THRESHOLD


ROOT = os.path.join(os.path.dirname(__file__), "..")
SAMPLES = os.path.join(ROOT, "data", "samples")


class TestFaceIDSoftFail(unittest.TestCase):
    def test_missing_models_soft(self):
        fid = FaceID(model_dir="/tmp/definitely-missing-face-models")
        self.assertFalse(fid.available)
        self.assertEqual(fid.detect(np.zeros((100, 100, 3), np.uint8)), [])

    def test_threshold_is_documented_constant(self):
        self.assertEqual(COSINE_THRESHOLD, 0.363)
        fid = FaceID()
        if fid.available:
            self.assertEqual(fid.cosine_threshold, 0.363)


@unittest.skipUnless(os.path.isfile(os.path.join(SAMPLES, "lena.png")), "sample faces missing")
class TestFaceIDReal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fid = FaceID()
        if not cls.fid.available:
            raise unittest.SkipTest(cls.fid.error)

    def test_detect_lena_and_self_match(self):
        import cv2
        img = cv2.imread(os.path.join(SAMPLES, "lena.png"))
        hits = self.fid.detect(img)
        self.assertGreaterEqual(len(hits), 1)
        emb = hits[0].embedding
        self.assertIsNotNone(emb)
        gid, score = self.fid.match(emb, [("lena", emb)])
        self.assertEqual(gid, "lena")
        self.assertGreaterEqual(score, COSINE_THRESHOLD)

    def test_different_identities_below_threshold(self):
        import cv2
        a = cv2.imread(os.path.join(SAMPLES, "lena.png"))
        b = cv2.imread(os.path.join(SAMPLES, "face_obama.jpg"))  # messi sample
        ea = self.fid.best_frontal(self.fid.detect(a)).embedding
        eb = self.fid.best_frontal(self.fid.detect(b)).embedding
        gid, score = self.fid.match(ea, [("other", eb)])
        self.assertIsNone(gid)
        self.assertLess(score, COSINE_THRESHOLD)


class TestFaceTrackerReset(unittest.TestCase):
    def test_reset_clears_identity(self):
        fid = FaceID(model_dir="/tmp/missing")
        tr = FaceTracker(fid, gallery_fn=lambda: [])
        tr.last_golfer_id = "g1"
        tr.last_frame = 9
        tr.reset()
        self.assertIsNone(tr.last_golfer_id)
        self.assertEqual(tr.last_frame, -1)


if __name__ == "__main__":
    unittest.main()
