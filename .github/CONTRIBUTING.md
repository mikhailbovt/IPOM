# Feedback on IPOM

[Open an issue](https://github.com/mikhailbovt/IPOM/issues) for a bug, an unclear
contract or a proposed change. Please write in English.

A useful report shows a small input, the operation you applied, what changed and
what should have stayed fixed. Include the Python and PyTorch versions, device,
dtype and commit when they affect reproduction. Use synthetic values and omit
private data, credentials and model weights.

For a new operator, describe its read set, write set and a counterexample that
would invalidate its intended behavior. For a numerical discrepancy, give the
two outputs and the tolerance you used.

Mikhail Bovt maintains the implementation. The project currently accepts
issue reports and design feedback only. Please keep source patches, third-party
code and authored assets out of submissions. The [license](../LICENSE) permits
forks and independent modifications.

Report a suspected vulnerability through the repository's
[private reporting channel](https://github.com/mikhailbovt/IPOM/security/advisories/new).
