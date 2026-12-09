# Security

TurboNacrith is a preview. Please report security problems (for example a crafted `.tnc` file that makes `tn` or
the desktop app write outside the extraction folder, crash, or use unbounded memory) privately: through GitHub's
"Report a vulnerability" button on the repository's Security tab where it is offered, otherwise by opening an issue
that asks for a private contact without giving the details.

What the programs do that matters for security:

- They download the model once from huggingface.co over HTTPS, at a pinned revision, and check the SHA-256 of
  every file before use and on every run. `HF_ENDPOINT` changes the server; the hashes still have to match.
- Extraction never writes outside the destination folder and never through a symbolic link; a failed run leaves
  no partial output file.
- The release binaries are not code-signed. Check downloads against `SHA256SUMS` on the release page.
