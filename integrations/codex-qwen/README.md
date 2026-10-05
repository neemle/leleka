# Console harness integration

The installed `codex-qwen` launcher and `codex-qwen-ctl` controller share
`~/.local/share/codex-qwen/qwen_local.py`. The patch adds an explicitly
experimental profile; ordinary Strata continues to require `with-key`.
The controller requires `--kv-mode without-key` when choosing this profile.

Apply `v-only-profile.patch` to the matching controller version after preserving
a private backup. Copy `scripts/strata-agent-profile.py` to the existing private
helper location on the GPU host. Its executable and routing artifact paths
must point to the tested private build and model-bound routing artifact.
Weights, private server configurations and credentials are not part of this patch.

`qwen-codex` and `qwen-codex-ctl` are equivalent names for the existing launchers.
On this development laptop both aliases have been installed and share the
same configuration and Responses adapter.

```sh
qwen-codex-ctl start strata-next-v-only --kv-mode without-key --layout 1x256 --kv-cache q8_0
qwen-codex
qwen-codex-ctl stop
qwen-codex-ctl start strata-next-baseline --kv-mode with-key --layout 1x256 --kv-cache q8_0
```

This is an experiment entry point. A profile being loadable does not mean its
model quality or multi-day stability gate has passed. See the experiment report
before using it for a real project.
