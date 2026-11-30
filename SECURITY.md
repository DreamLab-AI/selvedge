# Security policy

Selvedge reads model files that may come from anyone. A crash, a hang, an oversized allocation or a wrong manifest on a crafted file is a security bug, and we want to hear about it.

## Reporting

Use GitHub's private vulnerability reporting on this repository (Security → Report a vulnerability). Please include the smallest input that reproduces the problem, or the script that builds it, and the command you ran.

Do not open a public issue for a problem of the kinds listed below until a fix is released.

## What counts

- A panic, hang or attacker-sized allocation reachable from file contents.
- Two different files that produce equal manifests.
- A byte of a file that no digest in its manifest covers.
- A file that `selvedge` describes one way and a mainstream loader such as llama.cpp reads another way, where the manifest gives no sign of the difference.
- A tampered manifest that `verify` accepts.
- Terminal escape sequences from a file or manifest reaching the terminal unescaped.

## What does not

A manifest records the identity of a file. It is not a signature and carries no proof of who made the file. A matching manifest says the bytes are unchanged since the manifest was taken. It does not say the model is safe to run. See the [threat model](docs/threat-model.md).

## Supported versions

Before 1.0, only the latest release receives fixes.
