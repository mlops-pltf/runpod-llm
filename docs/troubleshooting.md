# Troubleshooting

## `up` keeps waiting

The first start downloads the weights, which can take 15 minutes for a 32B model. If it takes longer, open the
pod's logs in the RunPod console (**Pods → runpod-llm-&lt;name&gt; → Logs**). Common causes:

- **Out of memory:** lower `--max-len` or choose a bigger GPU.
- **Gated model:** set `HF_TOKEN` before `up`.
- **Unknown parser or argument:** the vLLM version in the image does not know it; check `--tool-parser`,
  `--reasoning-parser` and `--vllm-arg`.

## HTTP 403 with "error code: 1010"

RunPod's Cloudflare proxy rejects some default user agents, notably Python's `urllib`. Send your own
`User-Agent` header. curl, the OpenAI SDK and LiteLLM are not affected.

## HTTP 401

The request is missing the API key or uses the wrong one. `runpod-llm env` prints the right one.

## No GPU had capacity

Try again later, add more `--gpu` types, or use `--cloud ALL`.

## "pod not found on RunPod"

The pod was terminated outside this tool (for example in the console). `runpod-llm forget --name <name>` drops
the local record.

## `tunnel` or `ssh`: "no public SSH port yet"

The pod is stopped, still starting, or was created without `--ssh`. sshd is installed when the container starts,
so give it a minute after `up`. If it never appears, check the pod's logs for `runpod-llm: sshd setup failed`.
On Community Cloud, some machines have no public IP; use `--cloud SECURE`.

## `config: unknown option`

A key in a config file is not a long option name. `runpod-llm up --help` lists them; use `gpu`, not `gpus`.

## `start`: the GPU on the pod's host is taken

A stopped pod resumes only on the machine it was created on. If someone else has taken that GPU, it can't come
back there. Recreate it: `runpod-llm down --name NAME`, then `runpod-llm up --name NAME`. The weights download
again, and the base URL and API key change, so write the client settings out again.
