import asyncio

import pytest

from ambient import phone, sensors
from ambient.store import Store

PEER = "22:11:33:44:55:66"


def test_enroll_authenticated_pair_but_no_initial_link(monkeypatch, tmp_path):
    store = Store(tmp_path)
    store.set("profile", {"cameras": [{"id": "door"}], "sensors": {"door": True}})
    monkeypatch.setattr(phone, "paired_s23", lambda: [PEER])
    monkeypatch.setattr(phone, "classic_state", lambda _: False)
    assert phone.enroll_bluetooth(store) is False
    profile = store.get("profile")
    assert profile["cameras"] == [{"id": "door"}] and profile["sensors"]["door"]
    assert profile["sensors"]["bluetooth_transport"] == "paired_classic"
    assert profile["sensors"]["bluetooth"] == PEER
    assert PEER.encode() not in store.path.read_bytes()


def test_classic_does_not_use_record_as_proximity_and_tolerates_dropout(monkeypatch):
    feed = iter([False, False, False, True, False, None, False, False, False, True])

    async def observe(_):
        return next(feed)

    monkeypatch.setattr(phone, "classic_presence", observe)
    probe = sensors.Sensors(
        {
            "windows_session": False,
            "bluetooth": PEER,
            "bluetooth_transport": "paired_classic",
        }
    )

    async def run():
        return [(await probe.sample())[1]["bluetooth"] for _ in range(10)]

    assert asyncio.run(run()) == [
        None,
        None,
        None,
        True,
        None,
        None,
        None,
        None,
        False,
        True,
    ]


def test_ambiguous_pair_never_auto_selected(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(phone, "paired_s23", lambda: [PEER, PEER])
    with pytest.raises(ValueError):
        phone.enroll_bluetooth(store)
    assert store.get("profile") is None


def test_probe_only_an_authenticated_target_and_close_on_timeout(monkeypatch):
    calls = []

    async def probe(address):
        calls.append(address)
        raise TimeoutError

    monkeypatch.setattr(phone, "_uncached_classic_probe", probe)
    monkeypatch.setattr(phone, "classic_state", lambda _: None)
    assert asyncio.run(phone._classic_native(PEER)) is None and calls == []
    monkeypatch.setattr(phone, "classic_state", lambda _: True)
    assert asyncio.run(phone._classic_native(PEER)) is True and calls == []
    monkeypatch.setattr(phone, "classic_state", lambda _: False)
    assert asyncio.run(phone._classic_native(PEER)) is None and calls == [PEER]


def test_no_wifi_enrollment_until_live_mac_matches(tmp_path, monkeypatch):
    store = Store(tmp_path)
    fingerprint = "f" * 64
    monkeypatch.setattr(
        sensors, "wifi_binding", lambda ip: (fingerprint, "192.168.100.5")
    )
    monkeypatch.setattr(sensors, "wifi", lambda config: False)
    with pytest.raises(ValueError):
        phone.enroll_wifi(store, "192.168.100.21", PEER)
    assert store.get("profile") is None
    monkeypatch.setattr(sensors, "wifi", lambda config: True)
    phone.enroll_wifi(store, "192.168.100.21", PEER)
    assert store.get("profile")["sensors"]["wifi"]["home_network"] == fingerprint
    assert PEER.encode() not in store.path.read_bytes()


@pytest.mark.skipif(
    sensors.os.name != "nt", reason="Native Wi-Fi transport is Windows-only"
)
def test_other_wlan_yields_unknown_without_probing_phone(monkeypatch):
    config = {"ip": "192.168.100.21", "mac": PEER, "home_network": "a" * 64}
    monkeypatch.setattr(sensors, "wifi_binding", lambda _: ("b" * 64, "192.168.100.4"))
    monkeypatch.setattr(sensors, "_arp", lambda *_: pytest.fail("wrong WLAN"))
    assert sensors.wifi(config) is None


def test_invalid_bindings_do_not_become_probes():
    for forbidden in ("FF:FF:FF:FF:FF:FF", "00:00:00:00:00:00", "01:00:5E:00:00:01"):
        with pytest.raises(ValueError):
            sensors.wifi_config({"ip": "192.168.23.9", "mac": forbidden})
    with pytest.raises(ValueError):
        sensors.wifi_config({"ip": "203.0.113.9", "mac": PEER})
    with pytest.raises(ValueError):
        sensors.wifi_config(
            {"ip": "192.168.23.9", "mac": PEER, "home_network": "invalid"}
        )
