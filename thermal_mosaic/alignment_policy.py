"""Deterministic, immutable-on-resume policy records for alignment reviews.

Resolved settings are supplemented by hashes of every package Python source.
Those hashes bind fixed implementation choices that are not exposed as config
parameters; the snapshot is not a claim that every numeric gate is registered.
Data identities and approval hashes remain in the separate run configuration.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
from numbers import Real
from pathlib import Path

from . import __version__
from . import global_geometry, revisit_candidates, tracking_core
from .io import write_json


POLICY_FILENAME = 'alignment_policy.json'


def _source_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _algorithm_source_hashes():
    root = Path(__file__).resolve().parent
    paths = sorted(path for path in root.rglob('*.py')
                   if '__pycache__' not in path.relative_to(root).parts)
    if not paths:
        raise ValueError('Alignment policy requires readable package Python sources.')
    return {path.relative_to(root).as_posix(): _source_sha256(path) for path in paths}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')


def _fingerprint(payload):
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _numeric_setting(value):
    """Return whether a config value is numeric algorithm data, not metadata."""
    if value is None or isinstance(value, bool):
        return True
    if isinstance(value, Real):
        if not math.isfinite(value):
            raise ValueError('Alignment policy numeric settings must be finite.')
        return True
    if isinstance(value, (list, tuple)):
        return all(_numeric_setting(item) for item in value)
    return False


def _overrides(resolved, defaults):
    return {key: {'default': defaults[key], 'value': value}
            for key, value in resolved.items()
            if key in defaults and value != defaults[key]}


def snapshot_alignment_policy(config, preprocessing):
    """Return a JSON-safe resolved policy and canonical SHA-256, without time.

    Unknown orchestration keys remain outside the policy. Inherited matching
    keeps exactly the numeric keys recognized by tracking_core.DEFAULT_CONFIG;
    preprocessing keeps its selected variant and numeric/bool/null/list config.
    No source path, review name, approval note, or data identity is copied here.
    """
    if not isinstance(config, Mapping) or not isinstance(preprocessing, Mapping):
        raise ValueError('Alignment configuration and preprocessing must be mappings.')
    inherited = config.get('matching_config', {})
    if not isinstance(inherited, Mapping):
        raise ValueError('matching_config must be a mapping.')
    matching_input = {key: inherited[key] for key in tracking_core.DEFAULT_CONFIG
                      if key in inherited}
    matching = tracking_core._config(matching_input)
    matching = {key: matching[key] for key in tracking_core.DEFAULT_CONFIG}
    preprocessing_config = preprocessing.get('config', {})
    if not isinstance(preprocessing_config, Mapping):
        raise ValueError('Preprocessing config must be a mapping.')
    variant = preprocessing.get('variant')
    if variant not in ('raw', 'clahe', 'gaussian_clahe'):
        raise ValueError('Preprocessing policy requires an approved supported variant.')
    pre = {'variant': variant,
           'config': {key: value for key, value in preprocessing_config.items()
                      if isinstance(key, str) and _numeric_setting(value)}}
    revisit = revisit_candidates._config(config)
    global_alignment = global_geometry._settings(config)
    payload = {
        'schema_version': 1,
        'package_version': __version__,
        'resolved': {'revisit': revisit, 'global_alignment': global_alignment,
                     'matching': matching, 'preprocessing': pre},
        'non_default_overrides': {
            'revisit': _overrides(revisit, revisit_candidates.DEFAULT_CONFIG),
            'global_alignment': _overrides(global_alignment, global_geometry.DEFAULT_CONFIG),
            'matching': _overrides(matching, tracking_core.DEFAULT_CONFIG),
        },
        'algorithm_sources_sha256': _algorithm_source_hashes(),
        'source_hash_scope': 'All thermal_mosaic package .py files, including fixed internal gates not exposed as settings.',
        'no_automatic_parameter_retry': True,
    }
    # A JSON round trip makes tuples canonical lists and detaches caller-owned
    # configuration objects before the fingerprint is computed.
    payload = json.loads(_canonical(payload))
    return {**payload, 'fingerprint_sha256': _fingerprint(payload)}


def write_or_verify_alignment_policy(out, config, preprocessing):
    """Write the first snapshot, or require an exact valid existing snapshot.

    The caller creates ``out`` before calling this function. Existing policies
    are never rewritten, including when corrupt or different from current code.
    Returns the snapshot that was written or verified.
    """
    out = Path(out)
    path = out / POLICY_FILENAME
    snapshot = snapshot_alignment_policy(config, preprocessing)
    if path.exists():
        try:
            stored = json.loads(path.read_text())
            if not isinstance(stored, dict):
                raise ValueError('Expected a policy object.')
            stored_payload = {key: value for key, value in stored.items()
                              if key != 'fingerprint_sha256'}
            if stored.get('fingerprint_sha256') != _fingerprint(stored_payload):
                raise ValueError('Stored policy fingerprint is invalid.')
            if stored != snapshot:
                raise ValueError('Resolved settings, package version, or algorithm sources changed.')
        except (OSError, TypeError, ValueError) as error:
            raise ValueError(f'Alignment policy verification failed; existing policy preserved: {error}') from error
        return snapshot
    write_json(path, snapshot)
    return snapshot
