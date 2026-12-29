#!/usr/bin/env python3
"""Submit the acoustic UAV CNN training pipeline to GPU.ai Jobs."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlencode


DEFAULT_API_URL = "https://api.gpu.ai/v1"
DEFAULT_IMAGE = "ghcr.io/vexondefense/gpu-train.image:latest"
DEFAULT_REPO_URL = (
    "https://github.com/rothoma2/uav_cnn_audio_detection_intrd.git"
)
DEFAULT_DATASET_URL = (
    "https://github.com/saraalemadi/DroneAudioDataset.git"
)


def request(
    method: str,
    path: str,
    *,
    api_url: str,
    api_key: str,
    payload: Any = None,
) -> Any:
    url = f"{api_url.rstrip('/')}/{path.lstrip('/')}"
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key}",
        "Idempotency-Key": str(uuid.uuid4()),
    }
    if body is not None:
        headers["Content-Type"] = "application/json"

    request_object = urllib.request.Request(
        url,
        data=body,
        headers=headers,
        method=method,
    )
    try:
        with urllib.request.urlopen(request_object, timeout=60) as response:
            raw = response.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        print(
            f"HTTP {error.code} {error.reason} for {method} {url}",
            file=sys.stderr,
        )
        print(detail, file=sys.stderr)
        raise SystemExit(2) from error
    except urllib.error.URLError as error:
        raise SystemExit(
            f"Could not reach {url}: {error.reason}"
        ) from error


def check_public_image(image: str) -> None:
    """Verify anonymous GHCR pull access for the configured image."""
    if not image.startswith("ghcr.io/"):
        return

    repository, _, reference = image.removeprefix("ghcr.io/").partition(":")
    reference = reference or "latest"
    manifest_url = f"https://ghcr.io/v2/{repository}/manifests/{reference}"
    manifest_request = urllib.request.Request(
        manifest_url,
        headers={"Accept": "application/vnd.oci.image.manifest.v1+json"},
        method="GET",
    )

    try:
        with urllib.request.urlopen(manifest_request, timeout=30):
            return
    except urllib.error.HTTPError as error:
        if error.code != 401:
            raise SystemExit(
                f"Could not inspect {image}: HTTP {error.code}"
            ) from error

        challenge = error.headers.get("WWW-Authenticate", "")
        parameters = dict(re.findall(r'(\w+)="([^"]*)"', challenge))
        realm = parameters.get("realm")
        if not realm:
            raise SystemExit(f"GHCR did not provide an auth realm for {image}")

        token_query = {
            key: value
            for key, value in parameters.items()
            if key in {"service", "scope"}
        }
        token_url = f"{realm}?{urlencode(token_query)}"
        with urllib.request.urlopen(
            urllib.request.Request(
                token_url,
                headers={"Accept": "application/json"},
            ),
            timeout=30,
        ) as response:
            token_response = json.loads(response.read().decode("utf-8"))

        token = token_response.get("token") or token_response.get("access_token")
        if not token:
            raise SystemExit(f"GHCR did not return a pull token for {image}")

        authenticated_request = urllib.request.Request(
            manifest_url,
            headers={
                "Accept": "application/vnd.oci.image.manifest.v1+json",
                "Authorization": f"Bearer {token}",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(authenticated_request, timeout=30):
                return
        except urllib.error.HTTPError as manifest_error:
            raise SystemExit(
                f"GHCR image {image} is private or inaccessible"
            ) from manifest_error
    except urllib.error.URLError as error:
        raise SystemExit(f"Could not reach GHCR: {error.reason}") from error


def discover_gpu_candidates(
    *,
    api_url: str,
    api_key: str,
    max_price_per_hour: float,
    min_vram_gb: float,
    candidate_count: int,
    requested_types: list[str],
) -> list[dict[str, Any]]:
    catalog = request(
        "GET",
        "/jobs/gpu-types",
        api_url=api_url,
        api_key=api_key,
    )
    candidates = []
    for record in catalog.get("data", []):
        gpu_type = record.get("gpu_type")
        price = record.get("price_per_gpu_hour")
        if price is None:
            price = record.get("highest_price_per_gpu_hour")
        if not gpu_type or not record.get("available_now") or price is None:
            continue
        if requested_types and gpu_type not in requested_types:
            continue
        if float(record.get("vram_gb", 0)) < min_vram_gb:
            continue
        if float(price) > max_price_per_hour:
            continue
        candidates.append(
            {
                "gpu_type": gpu_type,
                "price_per_gpu_hour": float(price),
                "vram_gb": float(record.get("vram_gb", 0)),
            }
        )

    candidates.sort(
        key=lambda item: (item["price_per_gpu_hour"], -item["vram_gb"])
    )
    return candidates[:candidate_count]


def select_gpu_type(args: argparse.Namespace, api_key: str) -> str:
    requested_types = []
    if args.gpu_type:
        requested_types = [args.gpu_type]
    elif args.gpu_candidates:
        requested_types = [
            value.strip()
            for value in args.gpu_candidates.split(",")
            if value.strip()
        ]

    candidates = discover_gpu_candidates(
        api_url=args.api_url,
        api_key=api_key,
        max_price_per_hour=args.max_price_per_hour,
        min_vram_gb=args.min_vram_gb,
        candidate_count=args.candidate_count,
        requested_types=requested_types,
    )
    if not candidates:
        requested = ", ".join(requested_types) or "the GPU.ai catalog"
        raise SystemExit(
            "No available GPU.ai job GPU matched "
            f"{requested} under " + "$" + f"{args.max_price_per_hour:.2f}/hour "
            f"with at least {args.min_vram_gb:g} GB VRAM."
        )

    print("GPU.ai candidates:")
    for candidate in candidates:
        print(
            f"  {candidate['gpu_type']}: "
            "$" + f"{candidate['price_per_gpu_hour']:.2f}/hour, "
            f"{candidate['vram_gb']:g} GB VRAM"
        )
    selected = candidates[0]["gpu_type"]
    print(f"Selected GPU.ai GPU: {selected}")
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Submit UAV acoustic CNN training to GPU.ai Jobs."
    )
    parser.add_argument(
        "--api-url",
        default=os.environ.get("GPUAI_API_URL", DEFAULT_API_URL),
    )
    parser.add_argument(
        "--image",
        default=os.environ.get("UAV_IMAGE", DEFAULT_IMAGE),
    )
    parser.add_argument(
        "--gpu-type",
        default=os.environ.get("GPUAI_GPU_TYPE", ""),
        help="Explicit GPU type; omit to select from the GPU.ai catalog.",
    )
    parser.add_argument(
        "--gpu-candidates",
        default=os.environ.get(
            "GPUAI_GPU_CANDIDATES",
            "rtx_a6000,rtx_6000_ada,l40",
        ),
        help="Comma-separated GPU preference filter for automatic selection.",
    )
    parser.add_argument(
        "--candidate-count",
        type=int,
        default=int(os.environ.get("GPUAI_CANDIDATE_COUNT", "3")),
        help="Maximum number of candidates to display and consider.",
    )
    parser.add_argument(
        "--min-vram-gb",
        type=float,
        default=float(os.environ.get("GPUAI_MIN_VRAM_GB", "16")),
        help="Minimum VRAM required for automatic selection.",
    )
    parser.add_argument(
        "--max-price-per-hour",
        type=float,
        default=float(os.environ.get("GPUAI_MAX_PRICE_PER_HOUR", "1.00")),
    )
    parser.add_argument(
        "--name",
        default=os.environ.get("GPUAI_JOB_NAME", "uav-acoustic-cnn"),
    )
    parser.add_argument(
        "--repo-url",
        default=os.environ.get("UAV_REPO_URL", DEFAULT_REPO_URL),
    )
    parser.add_argument(
        "--repo-ref",
        default=os.environ.get("UAV_REPO_REF", "main"),
    )
    parser.add_argument(
        "--bootstrap-script",
        default=os.environ.get(
            "BOOTSTRAP_SCRIPT",
            "scripts/gpuai_bootstrap.sh",
        ),
    )
    parser.add_argument(
        "--repo-token-secret",
        default=os.environ.get("GPUAI_REPO_TOKEN_SECRET", ""),
        help="GPU.ai organization secret injected as GIT_TOKEN.",
    )
    parser.add_argument(
        "--dataset-url",
        default=os.environ.get("UAV_DATASET_URL", DEFAULT_DATASET_URL),
    )
    parser.add_argument(
        "--dataset-ref",
        default=os.environ.get("UAV_DATASET_REF", ""),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=int(os.environ.get("UAV_NUM_EPOCHS", "50")),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.environ.get("UAV_BATCH_SIZE", "32")),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("UAV_NUM_WORKERS", "4")),
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=float(os.environ.get("UAV_LEARNING_RATE", "0.0001")),
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=int(os.environ.get("GPUAI_JOB_TIMEOUT_SECONDS", "7200")),
    )
    parser.add_argument(
        "--memory-hint-mb",
        type=int,
        default=int(os.environ.get("GPUAI_MEMORY_HINT_MB", "4096")),
        help="Expected peak GPU memory in MiB; default is 4 GiB for this small CNN.",
    )
    parser.add_argument(
        "--compute-hint-pct",
        type=int,
        default=int(os.environ.get("GPUAI_COMPUTE_HINT_PCT", "25")),
        help="Expected GPU busy share percentage for GPU.ai scheduling.",
    )
    parser.add_argument(
        "--allow-sharing",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("GPUAI_ALLOW_SHARING", "true").lower()
        in {"1", "true", "yes", "on"},
        help="Allow this job to share a GPU with your other jobs.",
    )
    parser.add_argument(
        "--allow-restart",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("GPUAI_ALLOW_RESTART", "true").lower()
        in {"1", "true", "yes", "on"},
        help="Allow GPU.ai to stop/restart the job; required for sharing.",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Wait for completion and stream job logs.",
    )
    parser.add_argument(
        "--poll-seconds",
        type=float,
        default=float(os.environ.get("GPUAI_POLL_SECONDS", "10")),
    )
    parser.add_argument(
        "--download-outputs",
        type=Path,
        help="Download the completed /outputs archive into this directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the payload without submitting it.",
    )
    return parser.parse_args()


def download_outputs(
    *,
    api_url: str,
    api_key: str,
    job_id: str,
    destination: Path,
) -> None:
    output = request(
        "GET",
        f"/jobs/{job_id}/outputs",
        api_url=api_url,
        api_key=api_key,
    )
    if output.get("status") != "available" or not output.get("url"):
        print(
            "GPU.ai outputs are not available: "
            f"{output.get('message', output.get('status'))}"
        )
        return

    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / (
        output.get("filename") or f"gpuai-{job_id}-outputs.zip"
    )
    with urllib.request.urlopen(output["url"], timeout=120) as response:
        with archive.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    print(f"Downloaded GPU.ai outputs: {archive}")


def wait_for_job(
    *,
    api_url: str,
    api_key: str,
    job_id: str,
    poll_seconds: float,
) -> dict[str, Any]:
    after = 0
    last_status = None
    while True:
        job = request(
            "GET",
            f"/jobs/{job_id}",
            api_url=api_url,
            api_key=api_key,
        )
        status = job.get("status", "unknown")
        if status != last_status:
            print(f"GPU.ai job {job_id}: {status}")
            if job.get("status_reason"):
                print(f"Reason: {job['status_reason']}")
            last_status = status

        logs = request(
            "GET",
            f"/jobs/{job_id}/logs?after={after}&limit=500",
            api_url=api_url,
            api_key=api_key,
        )
        for chunk in logs.get("data", []):
            print(chunk.get("text", ""), end="")
        after = logs.get("next_after", after)

        if status in {"succeeded", "failed", "cancelled"}:
            return job
        time.sleep(poll_seconds)


def main() -> None:
    args = parse_args()
    if args.max_price_per_hour <= 0:
        raise SystemExit("--max-price-per-hour must be greater than zero")
    if args.timeout_seconds < 1:
        raise SystemExit("--timeout-seconds must be greater than zero")
    if args.poll_seconds <= 0:
        raise SystemExit("--poll-seconds must be greater than zero")
    if args.download_outputs and not args.wait:
        raise SystemExit("--download-outputs requires --wait")
    if args.epochs < 1:
        raise SystemExit("--epochs must be greater than zero")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be greater than zero")
    if args.workers < 0:
        raise SystemExit("--workers must not be negative")
    if args.candidate_count < 1:
        raise SystemExit("--candidate-count must be greater than zero")
    if args.min_vram_gb <= 0:
        raise SystemExit("--min-vram-gb must be greater than zero")
    if args.learning_rate <= 0:
        raise SystemExit("--learning-rate must be greater than zero")
    if args.memory_hint_mb <= 0:
        raise SystemExit("--memory-hint-mb must be greater than zero")
    if not 1 <= args.compute_hint_pct <= 100:
        raise SystemExit("--compute-hint-pct must be between 1 and 100")
    if args.allow_sharing and not args.allow_restart:
        raise SystemExit("--allow-sharing requires --allow-restart")

    env = {
        "BOOTSTRAP_REPO_URL": args.repo_url,
        "BOOTSTRAP_REF": args.repo_ref,
        "BOOTSTRAP_SCRIPT": args.bootstrap_script,
        "UAV_DATASET_URL": args.dataset_url,
        "UAV_NUM_EPOCHS": str(args.epochs),
        "UAV_BATCH_SIZE": str(args.batch_size),
        "UAV_NUM_WORKERS": str(args.workers),
        "UAV_LEARNING_RATE": str(args.learning_rate),
    }
    if args.dataset_ref:
        env["UAV_DATASET_REF"] = args.dataset_ref

    api_key = os.environ.get("GPUAI_API_KEY")
    if not args.dry_run and not api_key:
        raise SystemExit("Set GPUAI_API_KEY in the environment.")

    selected_gpu_type = args.gpu_type or "auto"
    if not args.dry_run:
        selected_gpu_type = select_gpu_type(args, api_key)

    payload = {
        "name": args.name,
        "image": args.image,
        "command": ["/usr/local/bin/redball-entrypoint"],
        "gpu_type": selected_gpu_type,
        "max_price_per_hour": args.max_price_per_hour,
        "memory_hint_mb": args.memory_hint_mb,
        "compute_hint_pct": args.compute_hint_pct,
        "allow_sharing": args.allow_sharing,
        "allow_restart": args.allow_restart,
        "timeout_seconds": args.timeout_seconds,
        "max_retries": 0,
        "env": env,
        "secrets": [args.repo_token_secret] if args.repo_token_secret else [],
    }

    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.dry_run:
        print("Dry run only. Remove --dry-run to submit the GPU.ai job.")
        return

    check_public_image(args.image)

    response = request(
        "POST",
        "/jobs",
        api_url=args.api_url,
        api_key=api_key,
        payload=payload,
    )
    print("GPU.ai job submitted:")
    print(json.dumps(response, indent=2, sort_keys=True))
    job_id = response.get("id")
    if not job_id:
        raise SystemExit("GPU.ai response did not contain a job id.")

    if args.wait:
        job = wait_for_job(
            api_url=args.api_url,
            api_key=api_key,
            job_id=job_id,
            poll_seconds=args.poll_seconds,
        )
        if args.download_outputs:
            download_outputs(
                api_url=args.api_url,
                api_key=api_key,
                job_id=job_id,
                destination=args.download_outputs,
            )
        if job.get("status") != "succeeded" or job.get("exit_code") not in {None, 0}:
            raise SystemExit(
                f"GPU.ai training job ended with status {job.get('status')}."
            )


if __name__ == "__main__":
    main()
