import os

import pytest

from harness_sdk.config.config import Config, build_config
from harness_sdk.config.yaml_values import coerce_bool, coerce_string, normalize_config_dict


def prepare():
    if hasattr(Config, '_instance'):
        del Config._instance


def reset():
    keys_to_delete = [key for key in os.environ if key.startswith('HA_')]
    for key in keys_to_delete:
        del os.environ[key]
    if hasattr(Config, '_instance'):
        Config._instance = None


@pytest.mark.parametrize(
    'value,expected',
    [
        (True, True),
        (False, False),
        (1, True),
        (0, False),
        ('true', True),
        ('TRUE', True),
        ('yes', True),
        ('no', False),
        ('on', True),
        ('off', False),
        ('1', True),
        ('0', False),
    ],
)
def test_coerce_bool(value, expected):
    assert coerce_bool(value) is expected


def test_coerce_bool_invalid():
    with pytest.raises(ValueError):
        coerce_bool('maybe')


def test_coerce_string():
    assert coerce_string(123) == '123'
    assert coerce_string(1.5) == '1.5'
    assert coerce_string('hello') == 'hello'


def test_normalize_config_dict_service_name():
    config = {'service_name': 123}
    normalize_config_dict(config, {'service_name': 'otel-sdk'})
    assert config['service_name'] == '123'


def test_build_config_service_name_int(tmp_path):
    prepare()
    config_file = tmp_path / 'config.yaml'
    config_file.write_text('service_name: 123\n', encoding='utf-8')
    os.environ['HA_CONFIG_FILE'] = str(config_file)

    agent_config, *_ = build_config()
    assert agent_config.service_name.value == '123'
    reset()


@pytest.mark.parametrize(
    'yaml_text,field,expected',
    [
        ('gen_ai:\n  enabled: 1\n', 'enabled', True),
        ('gen_ai:\n  enabled: "yes"\n', 'enabled', True),
        ('gen_ai:\n  enabled: "no"\n', 'enabled', False),
        ('gen_ai:\n  payload_capture_enabled: 1\n', 'payload_capture_enabled', True),
        ('gen_ai:\n  payload_evaluation_enabled: "yes"\n', 'payload_evaluation_enabled', True),
        ('gen_ai:\n  payload_evaluation_enabled: 1\n', 'payload_evaluation_enabled', True),
    ],
)
def test_build_config_gen_ai_bool_coercion(tmp_path, yaml_text, field, expected):
    prepare()
    config_file = tmp_path / 'config.yaml'
    config_file.write_text(yaml_text, encoding='utf-8')
    os.environ['HA_CONFIG_FILE'] = str(config_file)

    agent_config, *_ = build_config()
    assert getattr(agent_config.gen_ai, field).value is expected
    reset()


@pytest.mark.parametrize(
    'bad_config',
    [
        {'gen_ai': {'enabled': 'hello'}},
        {'gen_ai': 'hello'},
        {'logging': 'hello'},
        {'enabled': 'hello'},
    ],
)
def test_uncoercible_values_fall_back_to_defaults(tmp_path, monkeypatch, bad_config):
    import yaml
    reset()
    cfg = tmp_path / 'config.yaml'
    cfg.write_text(yaml.safe_dump(bad_config))
    monkeypatch.setenv('HA_CONFIG_FILE', str(cfg))
    agent_config = build_config()[0]
    assert agent_config.enabled.value is True
    assert agent_config.gen_ai.enabled.value is False
    reset()


@pytest.fixture
def caplog(caplog):
    # harness_sdk loggers set propagate=False, so attach caplog's handler directly.
    from harness_sdk.config import yaml_values
    yaml_values.logger.addHandler(caplog.handler)
    yield caplog
    yaml_values.logger.removeHandler(caplog.handler)


def test_normalize_logs_field_path(caplog):
    caplog.set_level('WARNING')
    result = normalize_config_dict({'gen_ai': {'enabled': 'hello'}}, {'gen_ai': {'enabled': False}})
    assert result == {'gen_ai': {'enabled': False}}
    assert 'gen_ai.enabled' in caplog.text


def test_warning_does_not_log_raw_value(caplog):
    caplog.set_level('WARNING')
    normalize_config_dict({'gen_ai': {'enabled': 'sk-SECRET'}}, {'gen_ai': {'enabled': False}})
    assert 'sk-SECRET' not in caplog.text
    assert 'str' in caplog.text


def test_huge_exponent_is_rejected_quickly():
    from harness_sdk.config.yaml_values import coerce_int
    with pytest.raises(ValueError):
        coerce_int('1e999999999', 'int64')


@pytest.mark.parametrize(
    'bad_config',
    [
        {'reporting': {'endpoint': ['a']}},
        {'data_capture': {'sse': 'hello'}},
        {'data_capture': {'sse': ['x']}},
    ],
)
def test_bad_proto_only_shapes_keep_other_settings(tmp_path, monkeypatch, bad_config):
    import yaml
    reset()
    bad_config['service_name'] = 'mine'
    cfg = tmp_path / 'config.yaml'
    cfg.write_text(yaml.safe_dump(bad_config))
    monkeypatch.setenv('HA_CONFIG_FILE', str(cfg))
    assert build_config()[0].service_name.value == 'mine'
    reset()


def test_yaml_date_does_not_break_boot(tmp_path, monkeypatch):
    reset()
    cfg = tmp_path / 'config.yaml'
    cfg.write_text('service_name: 2026-01-01\n')
    monkeypatch.setenv('HA_CONFIG_FILE', str(cfg))
    assert build_config()[0].service_name.value == '2026-01-01'
    reset()


def test_parse_failure_falls_back_to_defaults(tmp_path, monkeypatch):
    from google.protobuf import json_format
    from harness_sdk.config import config as config_module
    reset()
    real_parse = json_format.Parse
    calls = []

    def flaky_parse(text, message, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise json_format.ParseError('boom')
        return real_parse(text, message, **kwargs)

    monkeypatch.setattr(config_module.json_format, 'Parse', flaky_parse)
    agent_config, _, _, _, _, encoding = build_config()
    assert agent_config.service_name.value == 'otel-sdk'
    assert encoding == 'proto'
    reset()


# DC-4188: coercion of keys that exist only in the config proto.
@pytest.mark.parametrize(
    'value,kind,expected',
    [
        ('8080', 'int32', 8080), (' 8080 ', 'int32', 8080), ('+5', 'int32', 5),
        ('-5', 'int32', -5), (8080.0, 'int32', 8080), ('8080.0', 'int32', 8080),
        ('1e3', 'int32', 1000), (2**31, 'int64', 2**31),
    ],
)
def test_coerce_int(value, kind, expected):
    from harness_sdk.config.yaml_values import coerce_int
    assert coerce_int(value, kind) == expected


@pytest.mark.parametrize(
    'value,kind',
    [
        (True, 'int32'), (False, 'int32'), (8080.5, 'int32'), ('8080.5', 'int32'),
        ('abc', 'int32'), ('0x10', 'int32'), ('', 'int32'), (float('nan'), 'int32'),
        ([1], 'int32'), (2**31, 'int32'), (-1, 'uint32'),
    ],
)
def test_coerce_int_rejects(value, kind):
    from harness_sdk.config.yaml_values import coerce_int
    with pytest.raises(ValueError):
        coerce_int(value, kind)


@pytest.mark.parametrize(
    'bad_config,getter,expected',
    [
        ({'logging': {'log_file': {'file_path': 12345}}}, lambda c: c.logging.log_file.file_path.value, '12345'),
        ({'reporting': {'cert_file': 12345}}, lambda c: c.reporting.cert_file.value, '12345'),
        ({'reporting': {'metric_endpoint': 12345}}, lambda c: c.reporting.metric_endpoint.value, '12345'),
        ({'data_capture': {'sse': {'enabled': 1}}}, lambda c: c.data_capture.sse.enabled.value, True),
        ({'reporting': {'enable_grpc_loadbalancing': 1}}, lambda c: c.reporting.enable_grpc_loadbalancing.value, True),
        ({'data_capture': {'body_max_size_bytes': ' 8080 '}}, lambda c: c.data_capture.body_max_size_bytes.value, 8080),
        ({'service_name': 123}, lambda c: c.service_name.value, '123'),
        ({'gen_ai': {'enabled': 1}}, lambda c: c.gen_ai.enabled.value, True),
    ],
)
def test_proto_only_keys_are_coerced(tmp_path, monkeypatch, bad_config, getter, expected):
    import yaml
    reset()
    cfg = tmp_path / 'config.yaml'
    cfg.write_text(yaml.safe_dump(bad_config))
    monkeypatch.setenv('HA_CONFIG_FILE', str(cfg))
    assert getter(build_config()[0]) == expected
    reset()


def test_proto_only_uncoercible_value_is_ignored(tmp_path, monkeypatch):
    import yaml
    reset()
    cfg = tmp_path / 'config.yaml'
    cfg.write_text(yaml.safe_dump({'data_capture': {'sse': {'enabled': 'maybe'}}}))
    monkeypatch.setenv('HA_CONFIG_FILE', str(cfg))
    assert build_config()[0].data_capture.sse.enabled.value is False
    reset()
