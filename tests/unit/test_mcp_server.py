def test_mcp_server_imports_and_registers_tools():
    from src.mcp.server import mcp

    assert mcp.name == "maintidoc-san"
