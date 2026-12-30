"""Fedbot's private Modal worker: Baffle's sealed Glimmer server plus a required session secret.

Started by `private/worker.py`, not by hand. The 2-hour timeout is enforced by Modal, so it holds even if this
PC goes offline.
"""

import os

import modal

from baffle_modal.ephemeral_vllm import _run_ephemeral_worker_impl, ensure_model_cached, hf_vol, vllm_nightly_image
from baffle_modal.model_specs import get_model_family_spec
from baffle_modal.vllm_runtime import compute_host_memory_mib

MODEL = "meta-models/Muse-Glimmer-1.5-30B"
DEFAULT_LORA = "muse_glimmer_30b_fedbot_v1"
IDLE_SECONDS = 600

app = modal.App("fedbot-private")


@app.function(
    image=vllm_nightly_image,
    gpu="B200",
    memory=compute_host_memory_mib(MODEL, 1),
    ephemeral_disk=524288,
    volumes={"/cache": hf_vol},
    timeout=2 * 3600,
    max_containers=1,
)
def serve(session_auth: str, lora_name: str = DEFAULT_LORA) -> None:
    if len(session_auth) < 32:
        raise ValueError("a session secret is required")
    _run_ephemeral_worker_impl(MODEL, 1, 65536, IDLE_SECONDS, lora_name=lora_name, session_auth=session_auth)


@app.local_entrypoint()
def main() -> None:
    print(f"BAFFLE_MODAL_APP_ID {app.app_id}", flush=True)
    hf_tok = os.environ.get("BAFFLE_HF_TOKEN", "") or os.environ.get("HF_TOKEN", "")
    spec = get_model_family_spec(MODEL)
    repos = [MODEL, *([spec.speculative_draft_repo] if spec.speculative_draft_repo else [])]
    list(ensure_model_cached.starmap([(r, hf_tok) for r in repos]))
    lora = os.environ.get("FEDBOT_LORA", DEFAULT_LORA)
    serve.remote(os.environ["FEDBOT_SESSION_AUTH"], lora_name=lora)