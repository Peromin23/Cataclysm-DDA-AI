# Release qualification

Routine prereleases: commit with `[ai-release-after-tests]`. The gate requires quick Python/C++, synthetic PPO, security audit, Studio construction, and two five-step real-game smoke trials (visible ASCII and hidden Full HD), plus the existing installer candidate clean-install and reinstall checks. Native build is automatic. No long PPO, recovery, stress or performance tests are required.

For an unchanged native game, add `[ai-reuse-build]` to reuse the previous push's successful Windows build artifact if still available. Only Python/CI/docs changes are accepted; the exact reused binary is tested and published. Do not combine with full qualification or ai-build.

Extended qualification: `[ai-release-after-tests] [ai-full-qualification] [ai-build] [ai-smoke] [ai-gui-smoke] [ai-highlight-smoke] [ai-performance] [ai-training] [ai-recovery-test] [ai-audit]`. These long jobs remain available separately. CUDA and policy quality remain outside routine release checks.
