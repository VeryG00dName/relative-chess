"""Physical repetition identity, independent of engine hashes and piece IDs."""
import json


def physical_state_key(position, ep_live=True):
    """ep_live: a legal en-passant capture exists. Positions that differ only by a
    dead en-passant square are the same position (FIDE 9.2; the referee and Apeiron
    agree), so repetition checks pass the caller's independent answer."""
    ep = position['ep'] if ep_live else None
    if ep is not None:
        ep = {axis: int(ep[axis]) for axis in ('x', 'y')}
    return json.dumps({
        'pieces': sorted((int(piece['at']['x']), int(piece['at']['y']),
                          piece['kind'], piece['color']) for piece in position['pieces']),
        'turn': position['turn'], 'castling': ''.join(sorted(position['castling'])),
        'ep': ep, 'rules': position['rules']}, sort_keys=True, separators=(',', ':'))


def physical_matching_plies(keys):
    if not keys:
        raise ValueError('Need at least one physical state')
    return [ply for ply, key in enumerate(keys) if key == keys[-1]]
