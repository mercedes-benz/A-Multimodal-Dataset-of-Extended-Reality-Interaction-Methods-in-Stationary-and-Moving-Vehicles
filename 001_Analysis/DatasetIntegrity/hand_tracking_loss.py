# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Share of released rows marked as untracked by the hand tracking. Index tip and palm carry the same state."""

import session_io


def analyze_session(path):
    state = session_io.read_release(path, ["tracking_state_hand_index_tip"])["tracking_state_hand_index_tip"].dropna()
    return {"session": path.stem, "rows": len(state), "untracked_share": state.eq(0).mean()}
