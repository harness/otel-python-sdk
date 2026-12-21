"""Coerce YAML-loaded values to protobuf-compatible JSON types."""
import copy
import datetime
import decimal

from google.protobuf.descriptor import FieldDescriptor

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
    raise ValueError(f'cannot coerce a {type(value).__name__} value to bool')


def coerce_string(value):
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    return value


_INT_RANGES = {
    'int32': (-2**31, 2**31 - 1),
    'int64': (-2**63, 2**63 - 1),
    'uint32': (0, 2**32 - 1),
    'uint64': (0, 2**64 - 1),
}
_WRAPPER_KINDS = {
    'google.protobuf.BoolValue': 'bool',
    'google.protobuf.StringValue': 'string',
    'google.protobuf.Int32Value': 'int32',
    'google.protobuf.Int64Value': 'int64',
    'google.protobuf.UInt32Value': 'uint32',
    'google.protobuf.UInt64Value': 'uint64',
}
_SCALAR_KINDS = {
    FieldDescriptor.TYPE_BOOL: 'bool',
    FieldDescriptor.TYPE_STRING: 'string',
    FieldDescriptor.TYPE_INT32: 'int32',
    FieldDescriptor.TYPE_SINT32: 'int32',
    FieldDescriptor.TYPE_SFIXED32: 'int32',
    FieldDescriptor.TYPE_INT64: 'int64',
    FieldDescriptor.TYPE_SINT64: 'int64',
    FieldDescriptor.TYPE_SFIXED64: 'int64',
    FieldDescriptor.TYPE_UINT32: 'uint32',
    FieldDescriptor.TYPE_FIXED32: 'uint32',
    FieldDescriptor.TYPE_UINT64: 'uint64',
    FieldDescriptor.TYPE_FIXED64: 'uint64',
}


def coerce_int(value, kind='int64'):
    """Coerce ints, whole floats and numeric strings; raise ValueError otherwise."""
    low, high = _INT_RANGES[kind]
    error = ValueError(f'cannot coerce a {type(value).__name__} value to {kind}')
    if isinstance(value, bool):
        raise error
    if isinstance(value, int):
        result = value
    elif isinstance(value, (float, str)):
        try:
            number = decimal.Decimal(value.strip() if isinstance(value, str) else value)
        except decimal.InvalidOperation:
            raise error from None
        if not number.is_finite() or number != number.to_integral_value():
            raise error
        # Bound-check before int(): int(Decimal('1e999999999')) would hang.
        if not low <= number <= high:
            raise error
        result = int(number)
    else:
        raise error
    if not low <= result <= high:
        raise error
    return result


def _field_kind(field):
    """Return (kind, sub_descriptor) for a proto field; both None if not coercible."""
    if field is None:
        return None, None
    is_repeated = getattr(field, 'is_repeated', None)
    if is_repeated is None:
        is_repeated = field.label == FieldDescriptor.LABEL_REPEATED
    if is_repeated:
        return None, None
    if field.type == FieldDescriptor.TYPE_MESSAGE:
        wrapper_kind = _WRAPPER_KINDS.get(field.message_type.full_name)
        if wrapper_kind:
            return wrapper_kind, None
        return None, field.message_type
    return _SCALAR_KINDS.get(field.type), None


def _find_field(descriptor, key):
    if descriptor is None:
        return None
    field = descriptor.fields_by_name.get(key)
    if field is not None:
        return field
    for candidate in descriptor.fields:
        if candidate.json_name == key:
            return candidate
    return None


def _template_kind(template_value):
    if isinstance(template_value, bool):
        return 'bool'
    if isinstance(template_value, int):
        return 'int64'
    if isinstance(template_value, str):
        return 'string'
    return None


def _coerce_scalar(value, kind):
    if value is None:
        return value
    if kind == 'bool':
        return coerce_bool(value)
    if kind == 'string':
        if isinstance(value, datetime.date):  # YAML parses bare dates
            return str(value)
        if not isinstance(value, (str, int, float)):
            raise ValueError(f'cannot coerce a {type(value).__name__} value to string')
        return coerce_string(value)
    return coerce_int(value, kind)


def normalize_config_dict(config_dict, template, path='', descriptor=None):
    """Coerce values in place to the types of the template and/or proto descriptor.

    Keys that exist only in the proto (not in the template) are coerced using
    ``descriptor``. A value that cannot be coerced (or whose container type is
    wrong) is replaced by the template default, or dropped when there is none,
    and logged with its field path, so a bad config value never prevents the
    agent from starting.
    """
    if not isinstance(config_dict, dict):
        return config_dict
    template = template if isinstance(template, dict) else {}
    for key, value in list(config_dict.items()):
        field = _find_field(descriptor, key)
        kind, sub_descriptor = _field_kind(field)
        has_template = key in template
        template_value = template.get(key)
        if kind is None and has_template and sub_descriptor is None:
            kind = _template_kind(template_value)
        elif has_template and kind == 'int64' and isinstance(template_value, bool):
            # bool is a subclass of int; never let an int-typed fallback win over a bool default.
            kind = 'bool'
        is_section = isinstance(template_value, dict) or sub_descriptor is not None
        if kind is None and not is_section:
            continue
        field_path = f'{path}.{key}' if path else str(key)
        try:
            if is_section:
                if isinstance(value, dict):
                    normalize_config_dict(
                        value, template_value, field_path, sub_descriptor
                    )
                else:
                    raise ValueError(f'expected a mapping, got {type(value).__name__}')
            else:
                config_dict[key] = _coerce_scalar(value, kind)
        except ValueError as exc:
            if has_template:
                logger.warning(
                    "Invalid config value for '%s' (%s); using default %r",
                    field_path, exc, template_value,
                )
                config_dict[key] = copy.deepcopy(template_value)
            else:
                logger.warning(
                    "Invalid config value for '%s' (%s); ignoring it", field_path, exc
                )
                del config_dict[key]
    return config_dict
