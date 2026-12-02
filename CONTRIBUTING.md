# Contributing

Issues and pull requests are welcome. For a security problem, follow [SECURITY.md](SECURITY.md) instead of opening an issue.

## Before you open a pull request

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked
cargo +1.85.0 test --workspace --locked   # the minimum supported Rust version
cargo deny check advisories licenses sources
```

CI runs the same checks, and the tests on Linux, macOS and Windows.

## Ground rules

- **Inputs are hostile.** Every length, count and offset read from a file is checked before it is used to index or allocate. No `unwrap`, `expect` or unchecked arithmetic on a path that file contents can reach.
- **Write the failing test first.** A parser fix arrives with the input that broke it.
- **Agree with the loader.** Where Selvedge and llama.cpp could read the same bytes differently, Selvedge either rejects the file or records a lint. Cite the loader source you checked.
- **Digests cover stored bytes.** Never hash decoded values.
- **No new cryptography.** Hashing uses SHA-256 from the RustCrypto `sha2` crate. Signing and envelope formats are out of scope; use an established tool around the manifest.
- **Small dependency tree.** A new dependency needs a reason in the pull request.
- **A format change** updates the specification, the JSON Schema where there is one, and the test vectors in the same pull request, and bumps the schema version if existing documents would stop verifying.
- **The hardened reader stays small.** `selvedge-tensor` depends on no other Selvedge crate, and a new dependency there needs a stronger reason than elsewhere.
- **No verdicts.** Output, documentation and error messages report measurements and comparisons. They never call a file or a model safe, clean, malicious or the like; tests scan the documentation for such words.
- **The minimum supported Rust version is 1.85.** Raising it is a deliberate change, noted in the changelog.
- **Documentation** is plain UK English. Every public item has rustdoc (`missing_docs` is denied), and crate READMEs are compiled as doctests.

## Licence

Contributions are accepted under the same terms as the project: MIT License or Apache License 2.0, at the user's option.
