"""Reuse the exact editor request for a verified unchanged launch environment."""

import json

from temsim.instrument_identity import instrument_input_identity as editor_preview_identity


class EditorLaunchCapture:
    """Keep one detached request payload for repeated launches in one column."""

    def __init__(self):
        self._identity = self._implementation = self._wire = None

    def snapshot(self, state, method, modes, revision):
        from temsim.calculation_manifest import solver_source_identity
        from temsim.instrument_snapshot import capture_instrument_snapshot

        # Include unannounced edits and external file contents on both GUI
        # admission and completion. A numerical revision alone cannot prove
        # this is the original model. The worker still verifies the snapshot.
        state.sample.ensure_upper_surface_reference()
        identity = editor_preview_identity(state, method, modes, revision)
        if identity == self._identity and self._implementation == solver_source_identity():
            return json.loads(self._wire)
        archived = capture_instrument_snapshot(state)
        data = archived.to_dict()
        # Hold bytes so a caller cannot mutate the record between launches.
        wire = json.dumps(data, allow_nan=False).encode("utf8")
        self._identity, self._implementation, self._wire = identity, archived.implementation, wire
        return data
