"""Smoke run of every step on a few hundred boards."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(*args, cwd=ROOT):
    out = subprocess.run([sys.executable, *map(str, args)], cwd=cwd, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_steps(tmp_path):
    from alpha_bidding.boards import Boards

    small = Boards.load(ROOT / "data" / "boards_10k.npz")
    Boards(small.north[:300], small.south[:300], small.tricks[:300], small.auctions[:300]).save(tmp_path / "b.npz")
    test = Boards.load(ROOT / "data" / "boards_test_2k.npz")
    Boards(test.north[:100], test.south[:100], test.tricks[:100], test.auctions[:100]).save(tmp_path / "t.npz")
    data = ["--boards", tmp_path / "b.npz", "--test", tmp_path / "t.npz"]
    assert "300 boards" in run("1_get_boards.py", "--boards", tmp_path / "b.npz")
    assert "saved" in run("3_imitation.py", *data, "--epochs", "1", "--d-model", "32", "--layers", "1",
                          "--out", tmp_path / "imitation.pt")
    assert "saved" in run("4_selfplay.py", *data, "--steps", "4", "--batch-size", "16", "--eval-every", "2",
                          "--init", tmp_path / "imitation.pt", "--out", tmp_path / "selfplay.pt")
    out = run("5_bid.py", tmp_path / "selfplay.pt", "AKT9.KT87532.Q4.", "QJ.A9.AKJ32.KQJ8", "--evaluate",
              "--test", tmp_path / "t.npz")
    assert "auction:" in out and "IMP loss" in out
