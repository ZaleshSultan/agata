import json
import shutil
import subprocess
from unittest.mock import Mock, call

import pytest

from telegram_agata import debian_neighbors


def test_probe_only_reads_fixed_iproute_tables(monkeypatch, capsys):
    ip = "/usr/sbin/ip"
    lookup = Mock(return_value=ip)
    run = Mock(return_value=subprocess.CompletedProcess([], 0, b"[]", b""))
    monkeypatch.setattr(shutil, "which", lookup)
    monkeypatch.setattr(subprocess, "run", run)

    exec(debian_neighbors.PROBE, {})  # noqa: S102 - fixed script with subprocess mocked

    lookup.assert_called_once_with("ip", path="/usr/sbin:/usr/bin:/sbin:/bin")
    assert run.call_args_list == [
        call([ip, "-j", *args], capture_output=True, check=True, timeout=2)
        for args in (
            ("-d", "address", "show", "up"),
            ("-4", "route", "show", "default"),
            ("-6", "route", "show", "default"),
            ("neigh", "show"),
        )
    ]
    assert json.loads(capsys.readouterr().out) == {
        "links": [],
        "routes": [],
        "neighbors": [],
    }


def test_normalize_preserves_physical_links_and_bridges_with_default_routes():
    def link(name, index, *, kind=None, link_type="ether", address="192.0.2.4"):
        return {
            "ifname": name,
            "ifindex": index,
            "link_type": link_type,
            "linkinfo": {"info_kind": kind},
            "flags": ["UP", "BROADCAST"],
            "operstate": "UP",
            "addr_info": [{"local": address, "prefixlen": 24}],
        }

    def neighbor(device, destination, state, mac="02:aa:bb:cc:dd:01"):
        return {"dev": device, "dst": destination, "state": state, "lladdr": mac}

    values = {
        "links": [
            link("enp1s0", 2),
            link("br-lan", 3, kind="bridge", address="198.51.100.14"),
            link("tailscale0", 4, kind="tun", link_type="none"),
            link("gretap0", 5, kind="gretap"),
            link("docker0", 6, kind="bridge"),
            {**link("enp2s0", 7), "operstate": "LOWERLAYERDOWN"},
        ],
        "routes": [
            {"dev": "enp1s0", "gateway": "192.0.2.1"},
            {"dev": "enp1s0", "gateway": "fe80::1"},
            {"nexthops": [{"dev": "br-lan", "gateway": "198.51.100.1"}]},
            {"dev": "tailscale0"},
            {"dev": "gretap0"},
            {"dev": "enp2s0"},
        ],
        "neighbors": [
            neighbor("enp1s0", "192.0.2.1", ["REACHABLE"]),
            neighbor("br-lan", "198.51.100.1", "STALE"),
            neighbor("enp1s0", "192.0.2.98", ["FAILED"]),
            neighbor("enp1s0", "192.0.2.99", ["INCOMPLETE"], mac=None),
            neighbor("tailscale0", "192.0.2.1", ["REACHABLE"]),
            neighbor("gretap0", "192.0.2.1", ["REACHABLE"]),
            neighbor("docker0", "192.0.2.1", ["REACHABLE"]),
        ],
    }

    assert debian_neighbors.normalize(values) == {
        "interfaces": [
            {"ifIndex": 2, "Name": "enp1s0"},
            {"ifIndex": 3, "Name": "br-lan"},
        ],
        "addresses": [
            {"InterfaceIndex": 2, "IPAddress": "192.0.2.4", "PrefixLength": 24},
            {"InterfaceIndex": 3, "IPAddress": "198.51.100.14", "PrefixLength": 24},
        ],
        "gateways": [
            {"InterfaceIndex": 2, "NextHop": "192.0.2.1"},
            {"InterfaceIndex": 2, "NextHop": "fe80::1"},
            {"InterfaceIndex": 3, "NextHop": "198.51.100.1"},
        ],
        "neighbors": [
            {
                "InterfaceIndex": 2,
                "IPAddress": "192.0.2.1",
                "LinkLayerAddress": "02:aa:bb:cc:dd:01",
                "State": "Reachable",
            },
            {
                "InterfaceIndex": 3,
                "IPAddress": "198.51.100.1",
                "LinkLayerAddress": "02:aa:bb:cc:dd:01",
                "State": "Stale",
            },
        ],
    }


@pytest.mark.parametrize(
    "values", [None, {}, {"links": [{}], "routes": [], "neighbors": [1]}]
)
def test_unusable_probe_responses_are_reported_as_invalid(values):
    with pytest.raises(ValueError):
        debian_neighbors.normalize(values)
