# Mattermost slash command server

`mattermost_server.py` serves multiple CERN Mattermost slash commands from one HTTP listener. Each URL path has its own command token, allowed users, and Python handler. The server acknowledges a command immediately, runs its handler in a worker thread, and sends the result privately through Mattermost's delayed response URL.

## Run the Indico command

The repository currently registers only the Indico handler, `indico_assistant:create_mattermost_handler`. Keep secrets in the repository's `.dir` directory, which Git ignores:

```text
.dir/
  indico_assistant.json
  mattermost.yaml
```

The Mattermost YAML file has this shape:

```yaml
commands:
  indico_assistant:
    slash_token: "<token from the Mattermost slash command>"
    allowed_users:
      - fmazzasc
    handler: indico_assistant:create_mattermost_handler
    options:
      config: .dir/indico_assistant.json
```

`allowed_users` accepts Mattermost usernames or user IDs. The `slash_token` is the token shown after creating the slash command; it is not an incoming webhook URL. Mattermost supplies a new delayed reply URL with each request.

From the repository root, start the listener:

```bash
./server/launch_mattermost_server.sh
```

The launcher also works when called from another directory. It looks for `.dir/mattermost.yaml` in the repository root, listens on all interfaces on port 8765, and prints the request URL pattern. For this workstation, configure the Mattermost command with method **POST** and URL `http://alipap1.cern.ch:8765/indico_assistant`. Keep the terminal open during a workstation test; Mattermost must be able to connect to the workstation and port. Use HTTPS in front of the listener for ongoing deployment.

To change the config file, bind address, or port:

```bash
MATTERMOST_SERVER_CONFIG=.dir/mattermost.yaml MATTERMOST_SERVER_HOST=127.0.0.1 MATTERMOST_SERVER_PORT=8766 ./server/launch_mattermost_server.sh
```

Paths inside the YAML `options` mapping are interpreted relative to the repository root. Restart the server after editing the YAML.

## Add a command

Create an importable Python module in the repository root or in `server/`. It must expose a factory that accepts the command's `options` mapping and returns a callable. The server invokes that callable with a `SlashRequest` and expects a string:

```python
def create_handler(options):
    def handle(request):
        # request.text is the text after the slash command.
        # Also available: command, user_id, user_name, channel_id.
        return "Result for " + request.text
    return handle
```

The returned callable can retain per-user conversation state. The server handles Mattermost token checks, the user allowlist, delayed replies, and a 15,000-character answer limit. The handler must validate its input and manage its own files, processes, and external requests. Install its dependencies in the Python environment used by the launcher.

Add the new command under `commands:` in `.dir/mattermost.yaml`, with its own Mattermost token and allowlist. For example, a future `traincrash` handler would use:

```yaml
commands:
  traincrash:
    slash_token: "<traincrash command token>"
    allowed_users:
      - fmazzasc
    handler: traincrash_mattermost:create_handler
    options:
      config: .dir/traincrash.json
```

Merge the `traincrash` entry under the existing `commands:` mapping. Create a matching Mattermost slash command whose POST URL ends in `/traincrash`, then restart the server. The trigger word in Mattermost can differ from the URL path. A `hyperlooptraintest` command follows the same pattern with its own key, token, and handler. Neither handler is implemented here. Their existing CLI scripts bootstrap their own Python environments, so wrappers should expose callable functions and use dependencies installed in the server's environment.

## Run an independent listener

Put only one command under `commands:` in a separate private YAML file and choose a different port:

```bash
MATTERMOST_SERVER_CONFIG=.dir/traincrash-mattermost.yaml MATTERMOST_SERVER_PORT=8766 ./server/launch_mattermost_server.sh
```

The Mattermost POST URL would then be `http://alipap1.cern.ch:8766/traincrash`. A command that runs longer than Mattermost's 30-minute delayed response window needs a different way to deliver its result.
