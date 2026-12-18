import asyncio
import json
import os
import httpx
from mcp.server.fastmcp import FastMCP

# Load configuration
base_dir = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(base_dir, "config.json"), "r") as f:
    CFG = json.load(f)

PROXY_PORT = CFG["ports"]["proxy"]
MCP_PORT = CFG["ports"]["mcp"]
PROXY_URL = f"http://localhost:{PROXY_PORT}/v1/models"
LLAMA_STATUS_URL = f"http://localhost:{PROXY_PORT}/proxy/llama-status"
LLAMA_UPDATE_URL = f"http://localhost:{PROXY_PORT}/proxy/llama-update"
LLAMA_UPDATE_STATUS_URL = f"http://localhost:{PROXY_PORT}/proxy/llama-update-status"
# Generic engine endpoints (engine=llama|strata) - the runner-agnostic way to query any backend.
ENGINE_STATUS_URL = f"http://localhost:{PROXY_PORT}/proxy/engine-status"
ENGINE_UPDATE_URL = f"http://localhost:{PROXY_PORT}/proxy/engine-update"
ENGINE_UPDATE_STATUS_URL = f"http://localhost:{PROXY_PORT}/proxy/engine-update-status"

API_KEY = (CFG.get("security", {}).get("api_key") or "").strip() or None
PROXY_HEADERS = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}

mcp = FastMCP("llama-proxy-remote", host="127.0.0.1", port=MCP_PORT)

@mcp.tool()
async def get_opencode_models() -> str:
    """
    Fetches the available models from the proxy and returns a ready-to-paste
    JSON block for the 'models' section of the opencode.jsonc file on another computer.
    """
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(PROXY_URL, headers=PROXY_HEADERS)
            response.raise_for_status()
            data = response.json()
            models = data.get("data", [])

            if not models:
                return "No models found in the proxy."

            # Build the structure expected by opencode
            models_obj = {m["id"]: {"name": m["id"]} for m in models}

            return json.dumps(models_obj, indent=2, ensure_ascii=False)
        except Exception as e:
            return f"Error communicating with the proxy: {str(e)}"

@mcp.tool()
async def get_full_provider_config() -> str:
    """
    Returns the complete provider.llama.cpp configuration, ready to paste
    into the 'provider' section of the opencode.jsonc file.
    """
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(PROXY_URL, headers=PROXY_HEADERS)
            response.raise_for_status()
            data = response.json()
            models = data.get("data", [])
            models_obj = {m["id"]: {"name": m["id"]} for m in models}

            full_config = {
                "llama.cpp": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "llama-server (local)",
                    "options": {
                        "baseURL": f"http://localhost:{PROXY_PORT}/v1"
                    },
                    "models": models_obj
                }
            }
            return json.dumps(full_config, indent=2, ensure_ascii=False)
        except Exception as e:
            return f"Error: {str(e)}"

@mcp.tool()
async def check_llama_version(force: bool = False) -> str:
    """
    Checks whether the installed llama.cpp is up to date (compares the version
    against the latest release on GitHub ggml-org/llama.cpp).
    By default returns the check result from proxy startup (no query to GitHub).
    force=True - always ask GitHub for the latest version.
    """
    url = LLAMA_STATUS_URL + ("?force=1" if force else "")
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(url, timeout=60, headers=PROXY_HEADERS)
            response.raise_for_status()
            return json.dumps(response.json(), indent=2, ensure_ascii=False)
        except Exception as e:
            return f"Error communicating with the proxy: {str(e)}"

@mcp.tool()
async def update_llama(force: bool = False) -> str:
    """
    Downloads and installs the latest llama.cpp from GitHub releases.
    After the update the proxy will use the new binary on the next server start.
    force=True forces a re-download even of the same version.
    """
    async with httpx.AsyncClient() as client:
        try:
            url = LLAMA_UPDATE_URL + ("?force=1" if force else "")
            response = await client.post(url, timeout=30, headers=PROXY_HEADERS)
            response.raise_for_status()
            state = response.json().get("state", response.json())
            while state.get("status") in ("checking", "downloading", "extracting"):
                await asyncio.sleep(3)
                r = await client.get(LLAMA_UPDATE_STATUS_URL, timeout=10, headers=PROXY_HEADERS)
                r.raise_for_status()
                state = r.json()
            return json.dumps(state, indent=2, ensure_ascii=False)
        except Exception as e:
            return f"Error: {str(e)}"

@mcp.tool()
async def check_strata_version(force: bool = False) -> str:
    """
    Checks whether the installed Strata engine is up to date (compares the version
    recorded in engine/BUILD.json against the latest release on GitHub Niko1221/Strata).
    By default returns the check result from proxy startup (no query to GitHub).
    force=True - always ask GitHub for the latest version.
    """
    url = ENGINE_STATUS_URL + "?engine=strata" + ("&force=1" if force else "")
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(url, timeout=60, headers=PROXY_HEADERS)
            response.raise_for_status()
            return json.dumps(response.json(), indent=2, ensure_ascii=False)
        except Exception as e:
            return f"Error communicating with the proxy: {str(e)}"

@mcp.tool()
async def update_strata() -> str:
    """
    Starts a Strata update: the proxy runs the repo's ./update.sh in the background
    (git pull + rebuild of the engine). It never rebuilds on its own - this tool only
    fires when called explicitly. Returns the initial update state; poll the engine
    update status (GET /proxy/engine-update-status?engine=strata) for progress.
    """
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(ENGINE_UPDATE_URL + "?engine=strata", timeout=30, headers=PROXY_HEADERS)
            response.raise_for_status()
            return json.dumps(response.json(), indent=2, ensure_ascii=False)
        except Exception as e:
            return f"Error: {str(e)}"

@mcp.tool()
async def check_engine_version(engine: str, force: bool = False) -> str:
    """
    Checks whether an engine is up to date, for any backend: engine is one of the enabled
    runner ids ("llama", "strata", "xolotl", "rustingstrata"). Compares the installed engine
    with the latest release on its GitHub repository. By default returns the check result from
    proxy startup (no query to GitHub). force=True - always ask GitHub for the latest version.
    """
    url = ENGINE_STATUS_URL + f"?engine={engine}" + ("&force=1" if force else "")
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(url, timeout=60, headers=PROXY_HEADERS)
            response.raise_for_status()
            return json.dumps(response.json(), indent=2, ensure_ascii=False)
        except Exception as e:
            return f"Error communicating with the proxy: {str(e)}"

@mcp.tool()
async def update_engine(engine: str) -> str:
    """
    Starts an update for any backend (engine is one of the enabled runner ids: "llama",
    "strata", "xolotl", "rustingstrata"). llama.cpp downloads a build; the others run their
    own update command in the background (git pull + rebuild, or `rustingstrata update`). It
    never updates on its own - this tool only fires when called explicitly. Returns the initial
    update state; poll GET /proxy/engine-update-status?engine=<engine> for progress.
    """
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(ENGINE_UPDATE_URL + f"?engine={engine}", timeout=30, headers=PROXY_HEADERS)
            response.raise_for_status()
            return json.dumps(response.json(), indent=2, ensure_ascii=False)
        except Exception as e:
            return f"Error: {str(e)}"

if __name__ == "__main__":
    mcp.run(transport="streamable-http")
