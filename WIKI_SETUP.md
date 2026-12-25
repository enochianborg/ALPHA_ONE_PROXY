# Wikipedia lookup configuration

1. Copy `wiki_config.example.json` to `wiki_config.json` in the proxy project directory.
2. Edit `wiki_config.json` and replace `your-contact@example.com` with your own email address or project contact URL.
3. Keep `wiki_config.json` private. Add `wiki_config.json` to `.gitignore` **before committing**.
4. Launch the proxy normally. `WIKI_LOOKUP` reads the file when invoked, so changes do not require reactivating the virtual environment.

Optional override: set `WIKI_CONTACT` in the process environment before launching the proxy. It takes precedence over the JSON file.

The contact is sent in the HTTP User-Agent to Wikimedia. It is not a login credential, and Wikimedia may log it. Use a dedicated project contact if you prefer.

Other proxy tools remain available even if Wikipedia contact configuration is missing. In that case WIKI_LOOKUP returns a configuration error rather than silently sending an unidentified request.
