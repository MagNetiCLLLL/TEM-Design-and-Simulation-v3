"""Availability shared by the desktop and electron gun transport actions."""


def transport_issue(state):
    from temsim.alignment_transaction import round_alignment_issue
    from temsim.optics.direct_alignment import _mode_matches
    from temsim.optics.transport_matching import DEFINITION

    issue = round_alignment_issue(state, DEFINITION.devices)
    if issue:
        return issue
    if not _mode_matches(state, DEFINITION):
        return "Column transport matching is unavailable in this operating mode."
    enabled = {lens.key for lens in state.lenses if lens.enabled}
    if not enabled.issuperset(DEFINITION.devices):
        return "Column transport matching requires C1, C2 and C3 to be enabled."
    return None
