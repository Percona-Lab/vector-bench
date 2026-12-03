"""A server built without performance_schema must never be handed its flags.

best-of-both-20261124 lost every MariaDB 12.3 unit to this: PR #20 put
`--performance-schema=OFF` in the tuned pass of every MySQL-family engine,
the MariaDB images are built with `-DPLUGIN_PERFSCHEMA=NO`, and mariadbd
exits 7 on an option it does not know ("unknown variable
'performance-schema=OFF'"). test_e33 checked the rendered argument list and
nothing started a server with it, so the run went ahead and measured only
Percona.

The rule is read from the build flags, not from a list of engine names, so
an engine added later -- or a MariaDB build that turns the plugin back on --
is held to whatever its own build says.
"""
import os

import pytest

from orchestrator import config as config_mod

ENGINES_DIR = os.path.join(config_mod.CONFIG_DIR, "engines")
ALL_ENGINES = sorted(f[:-4] for f in os.listdir(ENGINES_DIR)
                     if f.endswith(".yml"))


def built_without_perfschema(engine: str) -> bool:
    flags = (config_mod.load_engine(engine).get("build") or {}).get(
        "cmake_flags") or []
    return any(str(f).replace(" ", "") == "-DPLUGIN_PERFSCHEMA=NO"
               for f in flags)


WITHOUT = [e for e in ALL_ENGINES if built_without_perfschema(e)]


def _every_server_flag(engine: str):
    server = config_mod.load_engine(engine).get("server") or {}
    for section, flags in server.items():
        for flag in flags or []:
            yield section, str(flag)


def test_the_rule_has_something_to_hold():
    """If no engine is built without the plugin, this file tests nothing --
    say so rather than pass vacuously."""
    assert {"mariadb", "mariadb123"} <= set(WITHOUT)


@pytest.mark.parametrize("engine", WITHOUT)
def test_no_performance_schema_flag_in_any_section(engine):
    bad = [(s, f) for s, f in _every_server_flag(engine)
           if "performance-schema" in f or "performance_schema" in f]
    assert bad == [], (
        f"{engine} is built with -DPLUGIN_PERFSCHEMA=NO; the server rejects "
        f"these at startup: {bad}")


@pytest.mark.parametrize("engine", WITHOUT)
@pytest.mark.parametrize("resource_pass", ["normalized", "tuned"])
def test_rendered_args_carry_none_even_with_wait_instruments(
        engine, resource_pass, rendered_resources):
    args = config_mod.server_args(config_mod.load_engine(engine),
                                  resource_pass,
                                  rendered_resources[(engine, resource_pass)],
                                  wait_instruments=True)
    assert not any("performance" in a and "schema" in a for a in args)


@pytest.fixture(scope="module")
def rendered_resources():
    from harness.metrics import sysinfo
    info = sysinfo.collect()
    return {(e, p): config_mod.resolve_resources(config_mod.load_resources(p),
                                                 e, info)
            for e in WITHOUT for p in ("normalized", "tuned")}
