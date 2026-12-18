#!/usr/bin/env python3
"""Create / extend a Fairway Trace round session (golfer voice+face setup).

Examples:
  python tools/setup_round.py new --out output/sessions
  python tools/setup_round.py enroll --session output/sessions/round-... \\
      --video data/samples/setup_player1_face.mp4 --wav data/samples/setup_player1.wav
  python tools/setup_round.py show --session output/sessions/round-...
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fairway.round_session import new_session, RoundSession
from fairway.face_id import FaceID
from fairway.golfer_setup import enroll_golfer


def main():
    ap = argparse.ArgumentParser(description="Fairway Trace round-session setup")
    sp = ap.add_subparsers(dest="cmd", required=True)

    p_new = sp.add_parser("new", help="create an empty round session")
    p_new.add_argument("--out", default="output/sessions")
    p_new.add_argument("--name", default=None)

    p_en = sp.add_parser("enroll", help="enroll one golfer (voice + face)")
    p_en.add_argument("--session", required=True)
    p_en.add_argument("--video", required=True)
    p_en.add_argument("--wav", default=None)
    p_en.add_argument("--name", default=None, help="fallback if STT misses the name")
    p_en.add_argument("--player-num", type=int, default=None)
    p_en.add_argument("--handicap", type=float, default=None)
    p_en.add_argument("--vosk-model", default=None)

    p_show = sp.add_parser("show", help="print session summary")
    p_show.add_argument("--session", required=True)

    a = ap.parse_args()
    if a.cmd == "new":
        rs = new_session(a.out, name=a.name)
        print(json.dumps(dict(session_dir=rs.session_dir, session_id=rs.session_id), indent=2))
        return
    if a.cmd == "show":
        rs = RoundSession.load(a.session)
        print(json.dumps(dict(
            session_id=rs.session_id, dir=rs.session_dir,
            golfers=[dict(id=g.id, player_num=g.player_num, name=g.name,
                          handicap=g.handicap, embedding_count=g.embedding_count)
                     for g in sorted(rs.golfers.values(), key=lambda x: x.player_num)],
            recordings=len(rs.recordings), shots=len(rs.shots),
            gallery=len(rs.gallery()),
        ), indent=2))
        return
    if a.cmd == "enroll":
        rs = RoundSession.load(a.session)
        fid = FaceID()
        if not fid.available:
            print("ERROR: face models unavailable: %s" % fid.error, file=sys.stderr)
            sys.exit(2)
        g = enroll_golfer(rs, fid, a.video, wav_path=a.wav,
                          fallback_name=a.name, fallback_player_num=a.player_num,
                          fallback_handicap=a.handicap, vosk_model=a.vosk_model)
        print(json.dumps(dict(id=g.id, player_num=g.player_num, name=g.name,
                              handicap=g.handicap, embedding_count=g.embedding_count,
                              session=rs.session_dir), indent=2))
        return


if __name__ == "__main__":
    main()
