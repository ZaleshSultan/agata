"""Loopback SOCKS transport for the isolated player. Only connect to verified public IPs."""

import asyncio
import ipaddress
import socket

from telegram_agata.public_sources import public_ip


async def public_addresses(host, port):
    if port not in (80, 443) or not host or "%" in host:
        raise ValueError("invalid media endpoint")
    results = await asyncio.get_running_loop().getaddrinfo(
        host, port, type=socket.SOCK_STREAM
    )
    addresses = list(dict.fromkeys(item[4][0] for item in results))
    if not addresses or not all(public_ip(ip) for ip in addresses):
        raise ValueError("media endpoint is outside the public network")
    return sorted(addresses, key=lambda ip: ":" in ip)


async def relay(reader, writer):
    while chunk := await reader.read(65536):
        writer.write(chunk)
        await writer.drain()


class PublicVideoProxy:
    def __init__(self):
        self.clients = set()
        self.server = None

    async def start(self):
        self.server = await asyncio.start_server(self.accept, "127.0.0.1", 0)
        port = self.server.sockets[0].getsockname()[1]
        return {"server": f"socks5://127.0.0.1:{port}", "bypass": "<-loopback>"}

    async def close(self):
        if self.server:
            self.server.close()
            await self.server.wait_closed()
        clients = list(self.clients)
        for task in clients:
            task.cancel()
        await asyncio.gather(*clients, return_exceptions=True)

    async def accept(self, reader, writer):
        task = asyncio.current_task()
        if len(self.clients) >= 96:
            writer.close()
            return
        self.clients.add(task)
        outgoing = None
        streams = []
        try:
            async with asyncio.timeout(9):
                version, methods = await reader.readexactly(2)
                if version != 5 or 0 not in await reader.readexactly(methods):
                    return
                writer.write(b"\x05\x00")
                await writer.drain()
                version, command, reserved, kind = await reader.readexactly(4)
                if (version, command, reserved) != (5, 1, 0):
                    return
                if kind == 3:
                    size = (await reader.readexactly(1))[0]
                    host = (await reader.readexactly(size)).decode("ascii")
                elif kind in (1, 4):
                    raw = await reader.readexactly(4 if kind == 1 else 16)
                    host = str(ipaddress.ip_address(raw))
                else:
                    return
                port = int.from_bytes(await reader.readexactly(2), "big")
                for ip in await public_addresses(host, port):
                    try:
                        upstream, outgoing = await asyncio.open_connection(
                            ip, port, flags=socket.AI_NUMERICHOST
                        )
                        break
                    except OSError:
                        continue
                if outgoing is None:
                    return
                writer.write(b"\x05\x00\x00\x01" + bytes(6))
                await writer.drain()
            streams = [
                asyncio.create_task(relay(reader, outgoing)),
                asyncio.create_task(relay(upstream, writer)),
            ]
            await asyncio.wait(streams, return_when=asyncio.FIRST_COMPLETED)
        except (
            ValueError,
            EOFError,
            OSError,
            TimeoutError,
            asyncio.IncompleteReadError,
        ):
            pass
        finally:
            for stream in streams:
                stream.cancel()
            await asyncio.gather(*streams, return_exceptions=True)
            if outgoing is not None:
                outgoing.close()
            writer.close()
            self.clients.discard(task)
