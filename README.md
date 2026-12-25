# ALPHA ONE PROXY + Brigid

A local AI chat hub with an animated Pygame avatar, Piper speech, microphone input, web tools, Wikipedia lookup, and optional Automatic1111 image generation.

This repository contains two main programs:

- **`ALPHA_ONE_PROXY.py`**: the local proxy and tool dispatcher.
- **`Brigid.py`**: the animated Pygame interface with voice and text interaction.

The primary Windows workflow is to run `run_brigid.bat`, configure Wikipedia, run `build_exes.bat`, install Piper voices, configure your local LLM, and then launch the two built executables.

## Local service addresses

The supplied source is configured for the following services on the same computer:

| Service | Address | Purpose |
|---|---|---|
| ONE_PROXY | `http://127.0.0.1:11115` | Brigid's chat/tool endpoint |
| Built-in MCP | `http://127.0.0.1:8085/mcp` | Search and other MCP tools |
| llama-server | `http://127.0.0.1:11535` | Local LLM backend |
| Automatic1111 | `http://127.0.0.1:9020` | Optional Stable Diffusion image backend |

If you change any ports, keep the relevant settings in `ALPHA_ONE_PROXY.py` and `Brigid.py` consistent. The proxy does **not** automatically install or start llama-server or Automatic1111.

## Files and folders

- `animation.py`, `phoneme_animation.py`: avatar animation support.
- `audio_capture.py`, `stt.py`, `tts.py`, `voice_discovery.py`: microphone, transcription, speech, and Piper voice support.
- `llm_client.py`: Brigid's LLM client.
- `clipboard_helper.py`: copy/paste support.
- `personas/`: character image folders.
- `piper-files/`: user-provided Piper `.onnx` voices and their matching `.onnx.json` metadata.
- `pose_map_3x3.txt`, `pose_map_6x4.txt`, `pose_map_master_48.txt`: pose naming references.
- `run_brigid.bat`: Windows launcher/setup script; inspect its settings before running.
- `build_exes.bat`, `build_exes.py`: executable build helpers.
- `wiki_config.example.json`, `WIKI_SETUP.md`: Wikipedia contact configuration and setup instructions.

The following are **local runtime artifacts**, not required source files for GitHub: `venv/`, `__pycache__/`, `generated_images/`, `last_spoken_pitched.wav`, `websurf_debug.txt`, and `build_log.txt`.

## Quick start: clone, set up, build, run (Windows)

**This is the intended installation sequence for a new clone.** Keep the repository in the folder where you intend to run it.

### 1. Clone the repository

Clone or extract the project and open its root folder (the one containing `run_brigid.bat`, `build_exes.bat`, `ALPHA_ONE_PROXY.py`, and `Brigid.py`).

### 2. Run `run_brigid.bat` first

Run **`run_brigid.bat`** before anything else. It handles the initial setup, creates the Python virtual environment, and installs the required Python dependencies. Allow its installation steps to finish and check the console for errors before continuing.

### 3. Configure your own Wikipedia contact

Copy `wiki_config.example.json` to **`wiki_config.json`** in the project root. Edit the `wiki_contact` value to your own contact email or project URL. Do not publish this personal configuration file. See [Wikipedia setup](#wikipedia-setup-per-user-contact) and `WIKI_SETUP.md`.

### 4. Build the two executables

Run **`build_exes.bat`** from the project folder after setup completes. This builds the Windows executables:

- `ALPHA_ONE_PROXY.exe`
- `Brigid.exe`

Check the build output for errors. Do not assume a build succeeded just because a previous `.exe` already exists.

### 5. Install matching Piper voice files

Put your chosen Piper **`.onnx`** voice model and its **matching JSON metadata file** in `piper-files/`. The voice and metadata must correspond to one another. Brigid uses these files to discover voices and determine their playback sample rates. Keep at least one compatible persona image set under `personas/`.

### 6. Configure and start your local LLM

Run your own llama-server or compatible LLM service. The default proxy LLM endpoint is **`http://127.0.0.1:11535`**. Its model name/alias must match the model configured in `Brigid.py` (currently `qwen2.5-3b-chat` in the supplied source). If you change the host, port, or alias, update the corresponding settings so Brigid, ONE_PROXY, and your LLM agree **exactly**.

If you want Automatic1111 image generation, start Automatic1111 with API access on **`http://127.0.0.1:9020`**. It is an external service and is not started by the Brigid executables.

### 7. Run your newly built executables

Start **`ALPHA_ONE_PROXY.exe`** first, then start **`Brigid.exe`**. The proxy serves chat/tool requests on port **11115** and its built-in MCP server on port **8085**.

In Brigid, choose the persona, Piper voice, microphone, and audio output. Type a prompt or hold **Space** for push-to-talk; **Alt+M** toggles automatic listening. Brigid saves your choices in the local `config.json` file so they can be restored on restart.

### Optional: run directly from Python

For development or troubleshooting, after `run_brigid.bat` has prepared the environment, you may launch `ALPHA_ONE_PROXY.py` and `Brigid.py` in separate terminals using that environment. This is an alternative to the normal executable workflow, **not** an additional required installation step.

## Wikipedia setup: per-user contact

Wikipedia API requests require an identifiable application User-Agent. The contact address is **not** a Wikipedia password, login, or API key. It is sent as part of the HTTP request header and may appear in Wikimedia logs.

1. Copy `wiki_config.example.json` to `wiki_config.json` beside `ALPHA_ONE_PROXY.py`.
2. Open `wiki_config.json` and replace the example with **your own contact email or project contact URL**:

   ```json
   {
     "wiki_contact": "your-contact@example.com"
   }
   ```

3. Keep `wiki_config.json` private. It is excluded by `.gitignore` and must not be committed.

As an alternative, set the `WIKI_CONTACT` environment variable **in the same process environment that launches the proxy**. It overrides the JSON file. See `WIKI_SETUP.md` for details.

If no valid contact is configured, `WIKI_LOOKUP` reports a configuration error; other proxy tools can still operate.

## TOOLS column

The vertical **TOOLS** column beside Brigid's animated avatar provides:

| Tool | Use |
|---|---|
| `web_search` | Web text search |
| `web_search_exa` | Local MCP web search |
| `websurf` | Web snippets and image references |
| `WIKI_LOOKUP` | Wikipedia extracts, page URLs, and thumbnails |
| `generate_image` | Automatic1111 image generation |
| `Explicit` | Proxy's explicit image-generation tool |
| `list_sd_models` | List available Automatic1111 checkpoints |

Click a tool to select it. Query and prompt tools show an input and **Run** button; `list_sd_models` runs directly. **Enter** submits a focused tool input and **Esc** dismisses it. Results appear in the response pane; image results can appear in the media tile. Spoken results depend on a configured and functioning Piper TTS setup.

Image generation and model listing require Automatic1111. Search and Wikipedia requests require internet access.

## User preferences and privacy

Brigid automatically saves choices such as microphone index, output device, selected persona, voice, and pitch in `config.json`. This file is **per-user runtime state** and is excluded from Git. Do not commit your own saved settings.

The repository should commit **`wiki_config.example.json`**, not **`wiki_config.json`**. Do not commit personal voice recordings, generated media, API credentials, or environment files.

## Executables and distribution

The repository includes `run_brigid.bat` for setup and `build_exes.bat` for building the two executables. The steps above are the intended workflow for new clones. A correctly packaged standalone executable generally does not require the original development `venv/`, but it does not bundle external llama-server, Automatic1111, their models, or user-provided Piper voices unless the build explicitly includes them.

Test packaged executables on a clean machine before advertising them as standalone. GitHub Releases are a suitable place for large executable downloads; keep the source repository focused on source and reproducible build instructions.

## Troubleshooting

- **Wikipedia HTTP 403:** Verify your `wiki_config.json` or `WIKI_CONTACT` is being read by the running proxy. See `WIKI_SETUP.md`.
- **Image-generation timeout:** Check Automatic1111 API availability, generation progress, GPU memory, and the proxy's HTTP timeout settings.
- **No speech:** Verify that the selected Piper voice and JSON metadata exist, and that the selected output device is available.
- **No persona animation:** Verify that `personas/` contains a compatible image set.
- **No LLM response:** Verify the llama-server endpoint and model name match the proxy/Brigid configuration.

## License

See `LICENSE` for the repository's license. Third-party model weights, voice files, images, and external software may have their own terms; check those before redistribution.
