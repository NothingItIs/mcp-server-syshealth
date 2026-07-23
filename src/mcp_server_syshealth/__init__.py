"""mcp-server-syshealth — read-only system health tools over MCP."""

from mcp_server_syshealth.server import mcp

__all__ = ["mcp", "main"]


def main() -> None:
    """Console-script entry point: serve over stdio."""
    mcp.run()
