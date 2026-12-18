"""Multi-task WordGraph (2026-12-02): when a model folder holds wordgraph_mt.onnx (ourocr/wordgraph_mt.py: one trunk, a
task input) instead of the three WordGraphs, a request for wordgraph.onnx / wordgraph_tab.onnx / wordgraph_zh.onnx is
served by one shared session with the task fixed (0 base, 1 tab, 2 zh).  Every caller keeps its code."""
from __future__ import annotations

import os

import numpy as np

TASK = {"wordgraph.onnx": 0, "wordgraph_tab.onnx": 1, "wordgraph_zh.onnx": 2,
        "glyphtree.onnx": 0, "glyphtree_scan.onnx": 1}   # 12-02: + source-flagged GlyphTree (glyphtree_mt.onnx, input "src")
MT_FILE = {"wordgraph.onnx": ("wordgraph_mt.onnx", "task"), "wordgraph_tab.onnx": ("wordgraph_mt.onnx", "task"),
           "wordgraph_zh.onnx": ("wordgraph_mt.onnx", "task"), "glyphtree.onnx": ("glyphtree_mt.onnx", "src"),
           "glyphtree_scan.onnx": ("glyphtree_mt.onnx", "src")}
_SESS: dict = {}


def mt_path(path: str) -> str | None:
    """wordgraph_mt.onnx next to `path` when `path` is one of the three WordGraphs and is not there itself."""
    b = os.path.basename(path)
    if b not in TASK or os.path.exists(path):
        return None
    p = os.path.join(os.path.dirname(path), MT_FILE[b][0])
    return p if os.path.exists(p) else None


class TaskSess:
    """An ORT session of the multi-task model with its task input fixed; looks like a three-model session."""

    def __init__(self, sess, task: int, name: str = "task"):
        self.sess, self.task, self.name = sess, np.array([task], np.int64), name

    def get_inputs(self):
        return [i for i in self.sess.get_inputs() if i.name != self.name]

    def get_outputs(self):
        return self.sess.get_outputs()

    def run(self, out, feeds, *a, **k):
        feeds = dict(feeds)
        feeds[self.name] = self.task
        return self.sess.run(out, feeds, *a, **k)


def session(path: str, make, key=None):
    """TaskSess for `path` (make(mt_onnx) builds the shared session once per file and session setting `key`), or None."""
    p = mt_path(path)
    if p is None:
        return None
    if (p, key) not in _SESS:
        _SESS[(p, key)] = make(p)
    b = os.path.basename(path)
    return TaskSess(_SESS[(p, key)], TASK[b], MT_FILE[b][1])
