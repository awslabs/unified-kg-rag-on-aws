# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Report the hand-maintained pins that are behind upstream.

Dependabot does not move these (CONTRIBUTING.md, "Pins Dependabot does not
move"), so ``.github/workflows/pin-freshness.yml`` runs this weekly and opens
an issue with the report when one is behind:

- the data-plane base image (``ARG BASE_IMAGE`` in docker/Dockerfile): the
  digest its tag points to now, against the pinned one (a new digest is the
  same Python line with OS and Python patch updates). A new index whose
  images for the platforms the image builds for are the pinned ones (an
  attestation re-pushed, say) is not reported;
- the uv image the Dockerfile copies uv from: the latest uv release, and
  whether the pinned tag still has the pinned digest;
- the ADOT collector sidecar (iac/stacks/compute_stack.py): the latest
  release, and whether the pinned tag still has the pinned digest;
- the AWS CDK CLI CI installs (``npm install -g aws-cdk@...`` in
  .github/workflows/quality.yml): the latest npm release;
- the Trivy image the image scans run (``aquasec/trivy:...@sha256:...`` in
  .github/workflows/quality.yml, one pin for every job): the latest release,
  and whether the pinned tag still has the pinned digest;
- the apt pins of docker/Dockerfile (``libgomp1=...``, and a Debian security
  fix pinned before the base digest ships it): the version the base image's
  Debian repositories now offer (a superseded version leaves the repository
  and the build fails), and whether the base image already ships the pinned
  version (the pin can go).

Usage::

    python scripts/check_pins.py [--report report.md]

Exit status 0 when every pin is current, 1 when one is behind (the report
says which), 2 when a lookup failed: the report names each pin whose lookup
failed and why (a failed HTTP request names its URL), and still checks and
reports every other pin. A release past a pin held on purpose
(``HELD``) is listed in the report as held and does not count as behind; a
newer release inside the held series (a patch of it) does. Image digests come
from ``docker buildx imagetools inspect``; release versions from the GitHub
API (``GITHUB_TOKEN``, if set, raises its rate limit; a request it gets
refused, HTTP 403, is asked once more without it) and the npm registry;
the apt versions from ``apt-cache policy`` in the pinned base image
(``docker run``). Each docker command is tried three times, and an ECR
Public image (anonymous pulls are rate limited) once more on the registry
:data:`REGISTRY_FALLBACKS` names for it (Docker Hub, with the same digests);
a lookup that still fails reports the last command's stderr.
``tests/unit/test_check_pins.py`` keeps the pin patterns matching the files.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess  # nosec B404 - fixed argv, no shell
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = REPO_ROOT / "docker" / "Dockerfile"
COMPUTE_STACK = REPO_ROOT / "iac" / "stacks" / "compute_stack.py"
QUALITY_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "quality.yml"

_DIGEST = r"sha256:[0-9a-f]{64}"
_BASE_IMAGE = re.compile(
    rf"^ARG BASE_IMAGE=(?P<ref>[^@\s]+)@(?P<digest>{_DIGEST})$", re.M
)
_UV_IMAGE = re.compile(
    rf"^COPY --from=(?P<repo>ghcr\.io/astral-sh/uv):(?P<version>[0-9.]+)@(?P<digest>{_DIGEST}) ",
    re.M,
)
_COLLECTOR_VERSION = re.compile(r'^COLLECTOR_VERSION = "(?P<version>v[0-9.]+)"$', re.M)
_COLLECTOR_DIGEST = re.compile(rf'^\s+"(?P<digest>{_DIGEST})"$', re.M)
_COLLECTOR_REPOSITORY = "public.ecr.aws/aws-observability/aws-otel-collector"
_CDK_CLI = re.compile(r"npm install -g aws-cdk@(?P<version>[0-9.]+)")
_TRIVY_IMAGE = re.compile(
    rf"(?P<repo>aquasec/trivy):(?P<version>[0-9.]+)@(?P<digest>{_DIGEST})"
)
# A package of the runtime stage's `apt-get install` line, pinned: one per
# line, `        name=version \`.
_APT_PIN = re.compile(
    r"^\s+(?P<package>[a-z0-9][a-z0-9.+-]*)=(?P<version>\S+) \\$", re.M
)

# The platforms docker/Dockerfile builds for (Fargate x86_64 and Graviton).
IMAGE_PLATFORMS = ("linux/amd64", "linux/arm64")

UV_RELEASES = "https://api.github.com/repos/astral-sh/uv/releases/latest"
# The recent releases (newest first), for the newest one of a held series.
UV_RELEASE_LIST = "https://api.github.com/repos/astral-sh/uv/releases?per_page=100"
ADOT_RELEASES = (
    "https://api.github.com/repos/aws-observability/aws-otel-collector/releases/latest"
)
CDK_CLI_LATEST = "https://registry.npmjs.org/aws-cdk/latest"
TRIVY_RELEASES = "https://api.github.com/repos/aquasecurity/trivy/releases/latest"


@dataclass(frozen=True)
class Held:
    """A pin kept on a release series on purpose, with the reason."""

    series: str
    reason: str


# Releases past these series are reported as held, not behind (exit 0).
# Lift a hold by deleting its entry (CONTRIBUTING.md, "Pins Dependabot does
# not move").
HELD: dict[str, Held] = {
    "uv": Held(
        series="0.12",
        reason="0.13.0 has breaking changes (Python 3.15 as the default, the "
        "tar codec, constraint-file parsing) to check against the locks, the "
        "workflows and the image",
    ),
}


def _in_series(version: str, series: str) -> bool:
    return _version(version)[: len(_version(series))] == _version(series)


def _newest_in_series(tags: list[str], series: str) -> str | None:
    """The newest of the release ``tags`` inside ``series``, or None."""
    inside = [tag.lstrip("v") for tag in tags if _in_series(tag.lstrip("v"), series)]
    return max(inside, key=_version, default=None)


@dataclass(frozen=True)
class Report:
    """The pins behind upstream, the releases past a held pin, and the pins
    whose lookup failed (unchecked this run)."""

    behind: list[str]
    held: list[str]
    failed: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Pins:
    base_ref: str
    base_digest: str
    uv_repo: str
    uv_version: str
    uv_digest: str
    collector_version: str
    collector_digest: str
    cdk_cli_version: str
    trivy_repo: str
    trivy_version: str
    trivy_digest: str
    # (package, version) of each apt pin, in the Dockerfile's order.
    apt_pins: tuple[tuple[str, str], ...]


def _match(pattern: re.Pattern[str], text: str, where: Path) -> re.Match[str]:
    found = pattern.search(text)
    if found is None:
        raise ValueError(
            f"{where.relative_to(REPO_ROOT)}: no pin matches {pattern.pattern}"
        )
    return found


def read_pins(root: Path = REPO_ROOT) -> Pins:
    """The pins as the repository states them."""
    dockerfile = (root / DOCKERFILE.relative_to(REPO_ROOT)).read_text(encoding="utf-8")
    compute = (root / COMPUTE_STACK.relative_to(REPO_ROOT)).read_text(encoding="utf-8")
    quality = (root / QUALITY_WORKFLOW.relative_to(REPO_ROOT)).read_text(
        encoding="utf-8"
    )
    base = _match(_BASE_IMAGE, dockerfile, DOCKERFILE)
    uv = _match(_UV_IMAGE, dockerfile, DOCKERFILE)
    trivy = _match(_TRIVY_IMAGE, quality, QUALITY_WORKFLOW)
    others = {m.group(0) for m in _TRIVY_IMAGE.finditer(quality)} - {trivy.group(0)}
    if others:
        raise ValueError(
            f"{QUALITY_WORKFLOW.relative_to(REPO_ROOT)}: the image scans pin "
            f"different Trivy images: {sorted({trivy.group(0), *others})}"
        )
    apt = tuple((m["package"], m["version"]) for m in _APT_PIN.finditer(dockerfile))
    if not apt:
        raise ValueError(
            f"{DOCKERFILE.relative_to(REPO_ROOT)}: no pin matches {_APT_PIN.pattern}"
        )
    return Pins(
        base_ref=base["ref"],
        base_digest=base["digest"],
        uv_repo=uv["repo"],
        uv_version=uv["version"],
        uv_digest=uv["digest"],
        collector_version=_match(_COLLECTOR_VERSION, compute, COMPUTE_STACK)["version"],
        collector_digest=_match(_COLLECTOR_DIGEST, compute, COMPUTE_STACK)["digest"],
        cdk_cli_version=_match(_CDK_CLI, quality, QUALITY_WORKFLOW)["version"],
        trivy_repo=trivy["repo"],
        trivy_version=trivy["version"],
        trivy_digest=trivy["digest"],
        apt_pins=apt,
    )


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text))


@dataclass(frozen=True)
class Lookups:
    """The upstream lookups (network calls), replaceable in tests."""

    digest: Callable[[str], str]
    # ref -> {"os/arch": digest} of the images an index lists.
    platform_digests: Callable[[str], dict[str, str]]
    latest_release: Callable[[str], str]
    # The tag names of a repository's recent releases (no drafts or
    # pre-releases), for the newest one inside a held series.
    releases: Callable[[str], list[str]]
    latest_npm: Callable[[str], str]
    # (image, packages) -> {package: (installed, candidate)} as apt-cache
    # policy reports them in that image ("(none)": not installed).
    apt_policy: Callable[[str, tuple[str, ...]], dict[str, tuple[str, str]]]


def _same_images(pins: Pins, lookups: Lookups) -> bool:
    """Whether the base tag's index now lists the pinned images for every
    platform the image builds for."""
    pinned = lookups.platform_digests(f"{pins.base_ref}@{pins.base_digest}")
    current = lookups.platform_digests(pins.base_ref)
    return all(
        pinned.get(platform) is not None
        and pinned.get(platform) == current.get(platform)
        for platform in IMAGE_PLATFORMS
    )


def _check_base(pins: Pins, lookups: Lookups) -> list[str]:
    digest = lookups.digest(pins.base_ref)
    if digest != pins.base_digest and not _same_images(pins, lookups):
        return [
            f"- Base image `{pins.base_ref}` now points to `{digest}` "
            f"(pinned: `{pins.base_digest}`) in docker/Dockerfile. Bump the "
            "digest, re-check the apt pins, and build both images."
        ]
    return []


def _check_uv(pins: Pins, lookups: Lookups, held: list[str]) -> list[str]:
    latest_uv = lookups.latest_release(UV_RELEASES).lstrip("v")
    uv_hold = HELD.get("uv")
    if _version(latest_uv) <= _version(pins.uv_version):
        return []
    if uv_hold is not None and not _in_series(latest_uv, uv_hold.series):
        held.append(
            f"- uv {latest_uv} is released; held at {uv_hold.series} "
            f"(pinned: {pins.uv_version}): {uv_hold.reason}."
        )
        patch = _newest_in_series(lookups.releases(UV_RELEASE_LIST), uv_hold.series)
        if patch is not None and _version(patch) > _version(pins.uv_version):
            return [
                f"- uv {patch}, the newest {uv_hold.series} release, is released "
                f"(pinned: {pins.uv_version}, the image in docker/Dockerfile and "
                "`version:` of setup-uv in the workflows)."
            ]
        return []
    return [
        f"- uv {latest_uv} is released (pinned: {pins.uv_version}, the image "
        "in docker/Dockerfile and `version:` of setup-uv in the workflows)."
    ]


def _check_digest(ref: str, pinned: str, lookups: Lookups) -> list[str]:
    """Whether the pinned tag ``ref`` still has the ``pinned`` digest."""
    digest = lookups.digest(ref)
    if digest != pinned:
        return [
            f"- `{ref}` now has digest `{digest}` (pinned: `{pinned}`): the tag "
            "was re-pushed; check why before taking it."
        ]
    return []


def _check_adot(pins: Pins, lookups: Lookups) -> list[str]:
    latest_adot = lookups.latest_release(ADOT_RELEASES)
    if _version(latest_adot) > _version(pins.collector_version):
        return [
            f"- ADOT collector {latest_adot} is released (pinned: "
            f"{pins.collector_version}, iac/stacks/compute_stack.py)."
        ]
    return []


def _check_cdk(pins: Pins, lookups: Lookups) -> list[str]:
    latest_cdk = lookups.latest_npm(CDK_CLI_LATEST)
    if _version(latest_cdk) > _version(pins.cdk_cli_version):
        return [
            f"- AWS CDK CLI {latest_cdk} is released (pinned: "
            f"{pins.cdk_cli_version}, .github/workflows/quality.yml and "
            "iac/README.md)."
        ]
    return []


def _check_trivy(pins: Pins, lookups: Lookups) -> list[str]:
    latest_trivy = lookups.latest_release(TRIVY_RELEASES).lstrip("v")
    if _version(latest_trivy) > _version(pins.trivy_version):
        return [
            f"- Trivy {latest_trivy} is released (pinned: {pins.trivy_version}, "
            "the image scans in .github/workflows/quality.yml and "
            ".github/workflows/pin-freshness.yml reads it from there)."
        ]
    return []


def _check_apt(pins: Pins, lookups: Lookups) -> list[str]:
    behind: list[str] = []
    base = f"{pins.base_ref}@{pins.base_digest}"
    policy = lookups.apt_policy(base, tuple(name for name, _ in pins.apt_pins))
    for name, pinned in pins.apt_pins:
        installed, candidate = policy[name]
        if candidate != pinned:
            behind.append(
                f"- apt `{name}`: the base image's repositories now offer "
                f"`{candidate}` (pinned: `{pinned}`, docker/Dockerfile). Bump "
                "the pin: a superseded version leaves the repository and the "
                "image build fails."
            )
        elif installed == pinned:
            behind.append(
                f"- apt `{name}`: the base image already ships the pinned "
                f"`{pinned}` (a security upgrade the base digest now "
                "includes): drop it from docker/Dockerfile's apt-get line."
            )
    return behind


def check(pins: Pins, lookups: Lookups) -> Report:
    """One report line per pin that is behind, per held release, and per pin
    whose lookup failed: a failed lookup is reported and the other pins are
    still checked."""
    behind: list[str] = []
    held: list[str] = []
    failed: list[str] = []
    collector = f"{_COLLECTOR_REPOSITORY}:{pins.collector_version}"
    trivy = f"{pins.trivy_repo}:{pins.trivy_version}"
    checks: list[tuple[str, Callable[[], list[str]]]] = [
        (f"base image `{pins.base_ref}`", lambda: _check_base(pins, lookups)),
        ("uv release", lambda: _check_uv(pins, lookups, held)),
        (
            f"`{pins.uv_repo}:{pins.uv_version}` digest",
            lambda: _check_digest(
                f"{pins.uv_repo}:{pins.uv_version}", pins.uv_digest, lookups
            ),
        ),
        ("ADOT collector release", lambda: _check_adot(pins, lookups)),
        (
            f"`{collector}` digest",
            lambda: _check_digest(collector, pins.collector_digest, lookups),
        ),
        ("AWS CDK CLI release", lambda: _check_cdk(pins, lookups)),
        ("Trivy release", lambda: _check_trivy(pins, lookups)),
        (
            f"`{trivy}` digest",
            lambda: _check_digest(trivy, pins.trivy_digest, lookups),
        ),
        (
            "apt pins (" + ", ".join(name for name, _ in pins.apt_pins) + ")",
            lambda: _check_apt(pins, lookups),
        ),
    ]
    for what, run in checks:
        try:
            behind.extend(run())
        except Exception as e:  # noqa: BLE001 - reported per pin, the rest still run
            failed.append(f"- {what}: {type(e).__name__}: {e}")
    return Report(behind=behind, held=held, failed=failed)


class LookupFailed(RuntimeError):
    """A lookup that failed: a docker command on every attempt and every
    registry, or an HTTP request (the message names the URL)."""


# ECR Public limits anonymous pulls (429 toomanyrequests): a lookup there that
# fails is made again on Docker Hub, which publishes the same images with the
# same digests. ECR Public's docker/library mirrors Docker Hub's official
# images (the quality workflow's docker job pulls the base image the same
# way), and the ADOT collector is released to both (`docker buildx imagetools
# inspect` gives one index digest for a tag on each). A key ending in "/" is
# a namespace, any other one repository.
REGISTRY_FALLBACKS: dict[str, str] = {
    "public.ecr.aws/docker/library/": "docker.io/library/",
    "public.ecr.aws/aws-observability/aws-otel-collector": (
        "docker.io/amazon/aws-otel-collector"
    ),
}
# The waits (seconds) before each further attempt of a docker command.
RETRY_DELAYS: tuple[float, ...] = (10.0, 30.0)
_sleep = time.sleep


def _registries(ref: str) -> list[str]:
    """``ref``, then the same image on its fallback registry
    (:data:`REGISTRY_FALLBACKS`), if it has one."""
    repository = re.split(r"[:@]", ref, maxsplit=1)[0]
    for source, target in REGISTRY_FALLBACKS.items():
        if (
            repository.startswith(source)
            if source.endswith("/")
            else repository == source
        ):
            return [ref, target + ref.removeprefix(source)]
    return [ref]


def _docker(argv: list[str], timeout: int) -> str:
    """The stdout of ``docker *argv``, tried once more after each of
    :data:`RETRY_DELAYS`; a failure names the last attempt's stderr."""
    last = ""
    for delay in (*RETRY_DELAYS, None):
        try:
            return subprocess.run(  # nosec B603 B607 - fixed argv, no shell
                ["docker", *argv],
                check=True,
                capture_output=True,
                text=True,
                timeout=timeout,
            ).stdout
        except subprocess.CalledProcessError as e:
            last = f"exit {e.returncode}: {(e.stderr or '').strip()[-2000:]}"
        except subprocess.TimeoutExpired:
            last = f"no answer in {timeout} s"
        if delay is not None:
            _sleep(delay)
    raise LookupFailed(
        f"docker {' '.join(argv)}: failed {len(RETRY_DELAYS) + 1} times; {last}"
    )


def _on_registries(ref: str, lookup: Callable[[str], str]) -> str:
    """``lookup`` of ``ref``, then of the same image on each fallback
    registry (:func:`_registries`) while it fails."""
    failures: list[str] = []
    for candidate in _registries(ref):
        try:
            return lookup(candidate)
        except LookupFailed as e:
            failures.append(str(e))
    raise LookupFailed("; ".join(failures))


def _manifest(ref: str) -> dict[str, object]:
    """``ref``'s manifest (a multi-arch index for a tag) as buildx reads it."""
    out = _on_registries(
        ref,
        lambda candidate: _docker(
            [
                "buildx",
                "imagetools",
                "inspect",
                candidate,
                "--format",
                "{{json .Manifest}}",
            ],
            timeout=120,
        ),
    )
    manifest: dict[str, object] = json.loads(out)
    return manifest


def _image_digest(ref: str) -> str:
    """The digest ``ref`` (a tag) points to: its multi-arch index."""
    digest = str(_manifest(ref)["digest"])
    if not re.fullmatch(_DIGEST, digest):
        raise ValueError(f"{ref}: unexpected digest {digest!r}")
    return digest


def platform_digests(manifest: dict[str, object]) -> dict[str, str]:
    """{"os/arch[/variant]": digest} of the images an index lists, without
    its attestation manifests (platform ``unknown/unknown``). arm64's
    default variant (v8) is left out, as Docker names the platform."""
    found: dict[str, str] = {}
    for entry in manifest.get("manifests") or []:  # type: ignore[attr-defined]
        platform = entry.get("platform") or {}
        if platform.get("os", "unknown") == "unknown":
            continue
        variant = platform.get("variant")
        if platform["architecture"] == "arm64" and variant == "v8":
            variant = None
        key = "/".join(
            part for part in (platform["os"], platform["architecture"], variant) if part
        )
        found[key] = entry["digest"]
    return found


def _platform_digests(ref: str) -> dict[str, str]:
    return platform_digests(_manifest(ref))


def _apt_policy(image: str, packages: tuple[str, ...]) -> dict[str, tuple[str, str]]:
    """``apt-cache policy`` of ``packages`` in ``image``, after an update:
    {package: (installed, candidate)}."""
    out = _on_registries(
        image,
        lambda candidate: _docker(
            [
                "run",
                "--rm",
                "--entrypoint",
                "sh",
                candidate,
                "-c",
                'apt-get update -qq > /dev/null && apt-cache policy "$@"',
                "sh",
                *packages,
            ],
            timeout=600,
        ),
    )
    return parse_apt_policy(out, packages)


def parse_apt_policy(
    text: str, packages: tuple[str, ...]
) -> dict[str, tuple[str, str]]:
    """{package: (installed, candidate)} from ``apt-cache policy`` output."""
    found: dict[str, tuple[str, str]] = {}
    for block in re.split(r"^(?=\S+:$)", text, flags=re.M):
        header = re.match(r"^(\S+):$", block, re.M)
        installed = re.search(r"^\s+Installed: (\S+)$", block, re.M)
        candidate = re.search(r"^\s+Candidate: (\S+)$", block, re.M)
        if header and installed and candidate:
            found[header.group(1)] = (installed.group(1), candidate.group(1))
    missing = [p for p in packages if p not in found]
    if missing:
        raise ValueError(f"apt-cache policy reported no candidate for {missing}")
    return found


_ALLOWED_URLS = frozenset(
    {UV_RELEASES, UV_RELEASE_LIST, ADOT_RELEASES, CDK_CLI_LATEST, TRIVY_RELEASES}
)


def _get_json(url: str) -> Any:
    if url not in _ALLOWED_URLS:
        raise ValueError(f"refusing to fetch {url!r}: not one of the pinned sources")
    token = os.environ.get("GITHUB_TOKEN")
    if token and url.startswith("https://api.github.com/"):
        try:
            return _fetch_json(url, token)
        except LookupFailed as e:
            # Every source is a public endpoint, and a token can be refused
            # where an anonymous request is not (an organization's IP allow
            # list or token policy): ask once more without it.
            if not isinstance(e.__cause__, urllib.error.HTTPError) or (
                e.__cause__.code != 403
            ):
                raise
            try:
                return _fetch_json(url, None)
            except LookupFailed as anonymous:
                raise LookupFailed(f"{e}; without the token: {anonymous}") from e
    return _fetch_json(url, None)


def _fetch_json(url: str, token: str | None) -> Any:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        # nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected - only the allowlisted https URLs
        with urllib.request.urlopen(  # nosec B310 - only the allowlisted https URLs
            request, timeout=60
        ) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        raise LookupFailed(f"GET {url}: HTTP {e.code} {e.reason}{_reason(e)}") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise LookupFailed(f"GET {url}: {e}") from e


def _reason(error: urllib.error.HTTPError) -> str:
    """The ``message`` of an error response's JSON body (GitHub's says why it
    refused), as ``" (message)"``; empty when the body has none."""
    try:
        message = json.loads(error.read(4096) or b"null")["message"]
    except (OSError, ValueError, TypeError, KeyError):
        return ""
    return f" ({' '.join(str(message).split())[:200]})"


def _latest_release(url: str) -> str:
    return str(_get_json(url)["tag_name"])


def _releases(url: str) -> list[str]:
    return [
        str(release["tag_name"])
        for release in _get_json(url)
        if not release.get("draft") and not release.get("prerelease")
    ]


def _latest_npm(url: str) -> str:
    return str(_get_json(url)["version"])


NETWORK = Lookups(
    digest=_image_digest,
    platform_digests=_platform_digests,
    latest_release=_latest_release,
    releases=_releases,
    latest_npm=_latest_npm,
    apt_policy=_apt_policy,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--report", type=Path, help="write the Markdown report here")
    args = parser.parse_args(argv)
    try:
        pins = read_pins()
    except Exception as e:  # noqa: BLE001 - pins that cannot be read are exit 2
        result = Report(
            behind=[], held=[], failed=[f"- the pins: {type(e).__name__}: {e}"]
        )
    else:
        result = check(pins, NETWORK)
    for line in result.failed:
        print(f"check_pins: lookup failed: {line.removeprefix('- ')}", file=sys.stderr)
    report = render(result)
    print(report, end="")
    if args.report:
        args.report.write_text(report, encoding="utf-8")
    if result.failed:
        return 2
    return 1 if result.behind else 0


def render(result: Report) -> str:
    """The Markdown report: what is behind, what could not be looked up, then
    what is held."""
    if result.behind:
        report = (
            "These pins are behind upstream (weekly check, "
            "`scripts/check_pins.py`):\n\n" + "\n".join(result.behind) + "\n"
        )
    elif result.failed:
        report = "No pin the check could look up is behind.\n"
    else:
        report = "Every pin is current.\n"
    if result.failed:
        report += (
            "\nThe check could not look these up, so they are unchecked this "
            "week (the next run retries; the run's log has the rest):\n\n"
            + "\n".join(result.failed)
            + "\n"
        )
    if result.held:
        report += (
            "\nHeld on purpose (`HELD` in `scripts/check_pins.py`; not counted "
            "as behind):\n\n" + "\n".join(result.held) + "\n"
        )
    return report


if __name__ == "__main__":
    sys.exit(main())
