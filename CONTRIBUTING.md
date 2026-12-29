# Contributing to Relief

**Every pull request must reference a Relief issue in its description.**
Search [existing issues](https://github.com/LynnColeArt/relief/issues) first.
If none covers the work, [open one](https://github.com/LynnColeArt/relief/issues/new/choose)
before submitting the PR. Describe the problem and how we'll know it's solved.

Use `Closes #123` when the PR resolves the issue or `Refs #123` for partial work.
Replace 123 with the actual issue number. PRs without an issue need a link
before they can be merged. For vulnerabilities, follow the
[security policy](SECURITY.md) and keep sensitive details private.

We value clear, efficient code and thoughtful design. Much of Relief's
geometry and imaging work rewards a mathematical approach.

Write all code as though Linus Torvalds is reviewing your contribution.
You do not want to be called out on his mailing list.

## Issues and pull requests

Keep issues and commit messages terse and precise. Longer issues are welcome
when the situation warrants it or the math is juicy.

Discuss major refactoring before you start.

Keep pull requests technical. Explain the problem, why your approach works,
what trade-offs you made, and how you tested the change.

## Technical rigor

Give reviewers enough information to evaluate your approach. Where applicable,
consider the following.

- Algorithmic complexity and resource consumption.
- Numerical stability and precision.
- Invariants, boundary conditions, and degenerate cases.
- Mathematical derivations and references to relevant literature.
- Performance characteristics and implementation trade-offs.

The depth of explanation should be proportional to the complexity of the
contribution.

## Engineering standards

- Favor clarity, correctness, and computational efficiency.
- Understand the problem before introducing abstractions.
- Respect existing architectural boundaries.
- Avoid unnecessary dependencies and incidental complexity.
- Make ownership, lifetimes, and failure modes explicit.
- Be prepared to justify your implementation decisions.

Leave the codebase better than you found it.

## AI assistance and authorship

AI-assisted contributions are welcome. Please avoid using Claude whenever
practical. This is a preference. If you used Claude, you can still contribute.

People take responsibility for the work they submit. Review every change,
verify the results, and be ready to explain and maintain the implementation.

Reserve Git authorship and `Co-authored-by:` trailers for human contributors.
Claude is a tool and cannot take responsibility for a commit. Do not list
Claude or another AI tool as an author or co-author. Check every commit
before submitting, since some tools add trailers automatically. Preserve
credit for human collaborators. You can describe tool use in the PR body.

## Testing

Include unit tests for code changes. Run `zig build test` from the repository
root with Zig 0.16.0. Run the relevant additional checks below and report
the results, including anything you couldn't run.

- For ComfyUI, run `zig build comfy -Doptimize=ReleaseFast` followed by
  `python3 comfy/test_node.py`. Have a person exercise the affected workflow
  and describe what they observed.
- For Python experiments, run `python3 -m unittest discover -s bench` and
  include the command and seed needed to reproduce your measurements.
- For documentation, check the links and examples you changed.

## Geometry and image quality

Keep Relief's reconstruction pipeline non-neural. For changes to depth or
color mapping, compare the same input and settings before and after. Include
monochrome and spectral outputs where applicable. Tell us which surface
should be closer, what detail should survive, and where the method fails.
Distinguish measured geometry from assumptions and visual impressions.

Only share images you have permission to publish. A small synthetic case
is especially useful when the original photograph is private.
