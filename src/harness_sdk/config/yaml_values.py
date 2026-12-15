"""Coerce YAML-loaded values to protobuf-compatible JSON types."""
import copy

from harness_sdk.custom_logger import get_custom_logger

logger = get_custom_logger(__name__)

_TRUE_STRINGS = frozenset({'true', 'yes', 'on', '1'})
_FALSE_STRINGS = frozenset({'false', 'no', 'off', '0'})


def coerce_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _TRUE_STRINGS:
            return True
        if normalized in _FALSE_STRINGS:
            return False
    raise ValueError(f'cannot coerce {value!r} to bool')


def coerce_string(value):
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    return value


def normalize_config_dict(config_dict, template, path=''):
    """Coerce values in place to the template's types.

    A value that cannot be coerced (or whose container type is wrong) is
    replaced by the template default and logged with its field path, so a bad
    config value never prevents the agent from starting.
    """
    if not isinstance(config_dict, dict) or not isinstance(template, dict):
        return config_dict
    for key, value in list(config_dict.items()):
        if key not in template:
            continue
        field = f'{path}.{key}' if path else str(key)
        template_value = template[key]
        try:
            if isinstance(template_value, dict):
                if isinstance(value, dict):
                    normalize_config_dict(value, template_value, field)
                else:
                    raise ValueError(f'expected a mapping, got {type(value).__name__}')
            elif isinstance(template_value, bool):
                config_dict[key] = coerce_bool(value)
            elif isinstance(template_value, str) and not isinstance(value, str):
                config_dict[key] = coerce_string(value)
        except ValueError as exc:
            logger.warning(
                "Invalid config value for '%s' (%s); using default %r",
                field, exc, template_value,
            )
            config_dict[key] = copy.deepcopy(template_value)
    return config_dict
