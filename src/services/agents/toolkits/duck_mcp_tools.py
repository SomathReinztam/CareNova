
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from src import settings
from typing import List

MCP_URL = f"http://localhost:{settings.DDG_HOST_PORT}/mcp"
SERVER = {
    "duckduckgo": {
        "transport": "http",
        "url": MCP_URL,
    }
}


async def fetch_ddg_mcp_tools() -> List[BaseTool]:
    client = MultiServerMCPClient(SERVER)
    return await client.get_tools()



if __name__ == "__main__":
    import asyncio

    tools = asyncio.run(
        fetch_ddg_mcp_tools()
    )

    for t in tools:
        print("==="*8 + "name" + "==="*8 )
        print(t.name)
        print("==="*8 + "description" + "==="*8 )
        print(t.description)
        print("==="*8 + "args_schema" + "==="*8 )
        print(t.args_schema)
        print("\n"*6)



"""
python3 -m src.services.agents.toolkits.duck_mcp_tools


"""