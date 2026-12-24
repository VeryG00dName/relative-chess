"""Terminal-rule and input-feature identity; old replay is never relabelled."""
from gpu_schema import SCHEMA, RESOLVER_VERSION
RULES_VERSION = 'ordinary-rules-v3'
LEGACY_RULES_VERSION = 'bare-kings-v1'
DEFAULT_TRAIN_PLIES = 256
DEFAULT_EVAL_PLIES = 384


def engine_version(engine):
    return engine.request('presets').get('rules_version', LEGACY_RULES_VERSION)


def require_engine_version(engine):
    identity = engine.request('presets')
    actual = identity.get('rules_version', LEGACY_RULES_VERSION)
    if actual != RULES_VERSION:
        raise ValueError(f'Rules binary is {actual}; expected {RULES_VERSION}. Build/use the current rules binary.')
    if identity.get('tensor_schema', 1) != SCHEMA:
        raise ValueError('Rules binary has incompatible input features; build/use the current tensor-schema binary.')
    if identity.get('resolver_version') != RESOLVER_VERSION:
        raise ValueError('Rules binary has an incompatible move resolver; build/use the current binary.')
    return actual


def require_replay_compatibility(saved, reset_replay):
    if (saved and saved.get('replay_files') and not reset_replay
            and saved.get('rules_version', LEGACY_RULES_VERSION) != RULES_VERSION):
        raise ValueError('Saved replay uses older terminal rules. Choose a fresh output directory and '
                         '--reset-replay to retain weights/optimizer/RNG while discarding old replay.')
    if saved and saved.get('replay_files') and not reset_replay and saved.get('schema', 1) != SCHEMA:
        raise ValueError('Saved replay uses older input features. Choose a fresh output directory and '
                         '--reset-replay; weights/optimizer/RNG remain compatible, old rows do not.')


def validate_replay_rules(rows):
    for row in rows:
        if row.get('rules_version', LEGACY_RULES_VERSION) != RULES_VERSION:
            raise ValueError('Replay contains a different terminal-rules version; old rows are not relabelled.')
        if row.get('input', {}).get('schema', 1) != SCHEMA:
            raise ValueError('Replay contains older input features; old rows are not relabelled.')
