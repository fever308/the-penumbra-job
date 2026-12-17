# Feedback and Issue Reporting

**The Penumbra Job** is independently developed and maintained by a single maintainer.

## Pull Requests

**External pull requests are not currently accepted.** Development direction, architecture, and implementation remain solely with the maintainer. Unsolicited pull requests will be closed without review or merge.

## Bug Reports, Feedback, and Suggestions

Bug reports, visual artifact reports, technical feedback, and suggestions are welcome via the issue templates in this repository.

If an issue is unrelated to the path-tracing pipeline (for example, base compatibility-layer crashes, launcher issues, or controller input), please verify whether it also reproduces on upstream [Vodka](https://github.com/skuza-oss/vodka) and report base-layer defects upstream.

### When opening a bug report

Please include:

- The exact build version or commit hash.
- GPU model, VRAM, driver version, CPU, RAM, and OS version.
- Resolution, upscaler, Ray Reconstruction, and frame-generation settings.
- Which path-tracing options or `LARP_PT_*` flags were enabled (and confirm whether the issue reproduces on the baseline path-tracing path or only with experimental flags).
- Relevant logs and a short, factual description of what happened versus what was expected.

### Privacy and content rules

- **Do not** upload original title files, title executables, game assets, saves, shader caches, or proprietary runtime DLLs.
- **Do not** name or reference the underlying title in issue titles, descriptions, or attachments. Refer to it simply as "the title" or "the game."
- **Remove** personal usernames, machine names, local filesystem paths, and other identifying information from logs and reports before attaching them.

For project overview and current feature status, see [README.md](README.md).
