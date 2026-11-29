"""Read Debian's cached neighbors through fixed iproute2 show commands."""

import ipaddress

PROBE = """
import json
import shutil
import subprocess

ip = shutil.which("ip", path="/usr/sbin:/usr/bin:/sbin:/bin")
if not ip:
    raise SystemExit("iproute2 unavailable")

def read(*args):
    result = subprocess.run([ip, "-j", *args], capture_output=True, check=True, timeout=2)
    if len(result.stdout) > 1_048_576:
        raise SystemExit("Network table exceeds size limit")
    return json.loads(result.stdout)

print(json.dumps({
    "links": read("-d", "address", "show", "up"),
    "routes": read("-4", "route", "show", "default") + read("-6", "route", "show", "default"),
    "neighbors": read("neigh", "show"),
}))
"""

_LAN_LINK_KINDS = (None, "bridge", "bond", "team", "vlan", "macvlan", "ipvlan")
_STATES = {
    "REACHABLE": "Reachable",
    "STALE": "Stale",
    "DELAY": "Delay",
    "PROBE": "Probe",
    "PERMANENT": "Permanent",
}


def _records(rows, field):
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Invalid Debian network records: {field}")
    return rows


def _ip(value):
    if not isinstance(value, str):
        return None
    try:
        return ipaddress.ip_address(value.split("%", 1)[0])
    except ValueError:
        return None


def _interface(link, route_devices):
    name = link.get("ifname")
    index = link.get("ifindex")
    info = link.get("linkinfo") or {}
    flags = link.get("flags")
    if (
        isinstance(name, str)
        and name in route_devices
        and type(index) is int
        and index > 0
        and link.get("link_type") == "ether"
        and isinstance(info, dict)
        and info.get("info_kind") in _LAN_LINK_KINDS
        and isinstance(flags, list)
        and "UP" in flags
        and link.get("operstate") not in ("DOWN", "NOTPRESENT", "LOWERLAYERDOWN")
    ):
        return name, index
    return None


def normalize(values):
    """Adapt Debian's local cache to the common interface and neighbor report."""
    if (
        not isinstance(values, dict)
        or not {"links", "routes", "neighbors"} <= values.keys()
    ):
        raise ValueError("Invalid Debian network response")
    links = _records(values["links"], "links")
    routes = _records(values["routes"], "routes")
    neighbors = _records(values["neighbors"], "neighbors")
    default_hops = [
        hop
        for route in routes
        for hop in _records(route.get("nexthops", [route]), "nexthops")
        if isinstance(hop.get("dev"), str)
    ]
    route_devices = {route["dev"] for route in default_hops}
    interfaces, addresses = {}, []
    for link in links:
        interface = _interface(link, route_devices)
        if interface is None:
            continue
        name, index = interface
        interfaces[name] = index
        for entry in _records(link.get("addr_info", []), "addr_info"):
            address = _ip(entry.get("local"))
            prefix = entry.get("prefixlen")
            if (
                address is not None
                and type(prefix) is int
                and 0 <= prefix <= address.max_prefixlen
            ):
                addresses.append(
                    {
                        "InterfaceIndex": index,
                        "IPAddress": str(address),
                        "PrefixLength": prefix,
                    }
                )

    gateways = []
    for route in default_hops:
        device = route["dev"]
        gateway = _ip(route.get("gateway"))
        if device in interfaces and gateway is not None:
            gateways.append(
                {"InterfaceIndex": interfaces[device], "NextHop": str(gateway)}
            )

    rows = []
    for entry in neighbors:
        device = entry.get("dev")
        if not isinstance(device, str) or device not in interfaces:
            continue
        address = _ip(entry.get("dst"))
        mac = entry.get("lladdr")
        states = entry.get("state")
        if isinstance(states, str):
            states = [states]
        if address is None or not isinstance(mac, str) or not isinstance(states, list):
            continue
        state = next(
            (
                _STATES[flag]
                for flag in states
                if isinstance(flag, str) and flag in _STATES
            ),
            None,
        )
        if state:
            rows.append(
                {
                    "InterfaceIndex": interfaces[device],
                    "IPAddress": str(address),
                    "LinkLayerAddress": mac,
                    "State": state,
                }
            )

    return {
        "interfaces": [
            {"ifIndex": index, "Name": name} for name, index in interfaces.items()
        ],
        "addresses": addresses,
        "gateways": gateways,
        "neighbors": rows,
    }
