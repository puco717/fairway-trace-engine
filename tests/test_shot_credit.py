import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fairway.shot_credit import ShotCreditor
from fairway.round_session import UNASSIGNED


class TestShotCredit(unittest.TestCase):
    def test_credits_most_recent_face_before_impact(self):
        c = ShotCreditor()
        c.note_face("g1", 10)
        c.note_face("g2", 40)
        c.note_face("g1", 80)
        self.assertEqual(c.credit_at_impact(100), "g1")

    def test_same_golfer_twice_in_a_row(self):
        c = ShotCreditor()
        c.note_face("g2", 20)
        self.assertEqual(c.credit_at_impact(50), "g2")
        # next shot, same golfer shows face again — no turn order
        c.note_face("g2", 60)
        self.assertEqual(c.credit_at_impact(90), "g2")

    def test_unknown_face_unassigned(self):
        c = ShotCreditor()
        # no sightings
        self.assertEqual(c.credit_at_impact(50), UNASSIGNED)

    def test_face_after_impact_ignored(self):
        c = ShotCreditor()
        c.note_face("g1", 60)  # after impact 50
        self.assertEqual(c.credit_at_impact(50), UNASSIGNED)

    def test_restart_clears(self):
        c = ShotCreditor()
        c.note_face("g1", 10)
        c.reset()
        self.assertEqual(c.credit_at_impact(50), UNASSIGNED)
        self.assertIsNone(c.last_golfer_id)


if __name__ == "__main__":
    unittest.main()
