# Release process

Use the existing CDDA AI distribution workflow on the default `main` branch. The release gate must verify that `main` still points to the exact scheduled commit. Training, recovery, real-game smoke, and distribution must all use the Windows game artifact built from that same commit whenever game sources changed. Keep versioned game and agent ZIPs and installer EXE. The manifest contains component revisions and hashes; unchanged compatible game archives may be reused across releases. Do not delete earlier assets without checking all manifests.

A release must pass installer unit tests, standalone EXE UI smoke and candidate CPU clean install / idempotent reinstall / Studio smoke before making it public. Candidate install uses the exact staged manifest and archives; public GitHub download discovery is distinct. A failed candidate must not be published. Real-game and CUDA validation are separate, and their status must be stated truthfully. Experimental tags remain prereleases. Do not use GitHub's stable latest-release endpoint for experimental discovery.

Record changes in CHANGELOG.md, link exact revisions and CI reports in release notes, preserve notices, and retain representative results. Publish with the existing workflow; do not overwrite public versioned binaries. If an upload leaves a draft, inspect and remove or resolve that draft before retrying. Previous releases are historical and may have incomplete qualification.

For a qualification-only run, commit with marker `[ai-release-test]` without `[ai-package]`. This creates candidate packages, performs the same installation checks and uploads reports without publishing. Do not combine the markers: qualification-only takes precedence. Resolve outstanding real-game regression and recovery failures before authorizing a new public release.

## Conditional release

A commit with [ai-release-after-tests] plus the smoke, GUI, performance, training, recovery and audit markers schedules publication after successful exact-revision quick tests (including security), Windows integration and both PPO/recovery jobs. The gate rejects failed, skipped required jobs, stale branch heads and timeouts; the publisher pins the tested game binary and still performs clean CPU installation before publishing. This is a CPU prerelease qualification, not CUDA or gameplay-skill certification.
