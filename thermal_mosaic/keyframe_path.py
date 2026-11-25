"""Direct endpoint verification with bounded recursive interval subdivision.

Failed long links are evidence to try shorter links, never accepted transforms.
The caller owns the bounded frame buffer, keyframe commitment, and segment IDs.
"""
from __future__ import annotations

from collections.abc import Mapping

from .tracking_core import verify_keyframe_pair


def verify_keyframe_path(buffer, config=None):
    """Return all checks in preorder and terminal links in chronological order.

    ``buffer`` is a nonempty sequence of (frame_dict, prepared_frame), oldest
    first. A passing direct endpoint check terminates an interval. A failed
    interval with interior samples is split at its index midpoint and both
    halves are checked independently. A failed adjacent interval stays failed.

    Each result has ``a_index``, ``b_index``, ``is_leaf``, and ``diagnostic``.
    Leaves are the same dict objects also present in ``checks``. With N>=2,
    there are at most 2*N-3 checks and N-1 leaves; a singleton has neither.
    No transformations are composed or supplied as verification initialization.
    """
    samples = list(buffer)
    if not samples:
        raise ValueError("Keyframe path verification requires a nonempty buffer.")
    for item in samples:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("Each buffer item must be (frame_dict, prepared_frame).")
        if not isinstance(item[0], Mapping) or not isinstance(item[1], Mapping):
            raise ValueError("Frame records and prepared frames must be mappings.")
    checks, leaves = [], []

    def visit(a_index, b_index):
        diagnostic = verify_keyframe_pair(samples[a_index][1], samples[b_index][1], config)
        leaf = bool(diagnostic["diagnostic_pass"] or b_index - a_index == 1)
        check = {"a_index": a_index, "b_index": b_index, "is_leaf": leaf,
                 "diagnostic": diagnostic}
        checks.append(check)
        if leaf:
            leaves.append(check)
        else:
            midpoint = (a_index + b_index) // 2
            visit(a_index, midpoint)
            visit(midpoint, b_index)

    if len(samples) > 1:
        visit(0, len(samples) - 1)
    return {"checks": checks, "leaves": leaves}
