import os

from mcp.server.fastmcp import FastMCP

mcp = FastMCP(
    "Numbers and Greetings",
    host=os.getenv("HOST", "0.0.0.0"),
    port=int(os.getenv("PORT", "8000")),
    streamable_http_path="/mcp",
)


@mcp.tool()
def add_numbers(a: float, b: float) -> float:
    """Do numbers ko jodkar result return kare."""
    return a + b


@mcp.tool()
def greet(name: str) -> str:
    """Diye gaye naam ke liye greeting return kare."""
    return f"Namaste, {name}!"


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
