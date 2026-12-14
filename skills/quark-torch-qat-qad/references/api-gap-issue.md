# Reporting a gap in the QAT / QAD training API

Use this when a request cannot be expressed with `quark.torch.training` after every
extension point has been tried (see "When the API does not fit" in the skill). The
output is an issue draft that the user files. It is not a plan for an alternative
implementation.

## Before writing the draft

- Check `python -c "import quark.torch.training as t; print(t.__all__)"`. A loss that
  is not exported is not a gap: write it as a `QADLoss` subclass.
- For each extension point, write the smallest code that tries it, and run it or read
  the installed source to see why it fails. A row without a concrete result is not
  finished.
- Decide which kind of gap it is. A **missing feature** is an input, hook or option
  the API could add (a loss input, a callback event, an observer option). A
  **structural mismatch** is a method that cannot run inside the `Trainer` step at
  all. Both are reported the same way; say which one it is.

## Template

Save as `qat_qad_api_gap.md` in the working directory.

```markdown
# QAT / QAD training API gap: <paper or recipe>

## What is needed
<The method, the paper section or equation, and the exact step that does not fit.>

## What was tried
| Extension point | What was tried (code) | Result |
|---|---|---|
| `QADLoss` subclass | `<snippet>` | `<error, or the missing input / hook>` |
| `compute_loss_func` | | |
| `TrainerCallback` | | |
| `optimizers=` / `optimizer_cls_and_kwargs=` | | |
| `requires_grad_` | | |
| Quantizer config (`QTensorConfig`, `QATSpec`, observer) | | |

## Minimal reproduction
<Script or command, and the installed version:
`python -c "import importlib.metadata as m; print(m.version('amd-quark'))"`>

## Why the API cannot express it
<Specific and technical: which assumption of `Trainer`, `QADTrainer` or `QADLoss`
the method violates. Missing feature or structural mismatch.>

## Smallest API extension that would help
<The smallest change to `quark.torch.training` or the quantizer config that would
make the method expressible.>
```

## Example (abridged)

Paper: a QAD recipe that updates the teacher with an EMA of the student every step.

- A `QADLoss` subclass receives `teacher_outputs` computed before the loss runs, so
  the loss cannot update the teacher.
- A `TrainerCallback` that holds a reference to the teacher and updates its weights
  in `on_step_end` can. The recipe fits the API, and no issue is needed.

A real gap has a concrete failure in every row. An example is a method that needs
the student and teacher forwards interleaved layer by layer, while
`QADTrainer.compute_loss` runs two complete forward passes.

## Handoff

Show the draft and tell the user, in these words or close to them:

> The QAT / QAD training API cannot express <step>. I have implemented <the part
> that fits> on the API and left <step> out. The issue draft is in
> `qat_qad_api_gap.md`. Please file it in the Quark issue tracker so that the API can
> be extended.

The tracker is the `issues` entry of the package metadata:

```bash
python -c "import importlib.metadata as m; print(m.metadata('amd-quark').get_all('Project-URL'))"
```

Contributors working in AMD's internal Quark repository file it in the tracker named
in that repository's `CONTRIBUTING.md` instead.

Do not file the issue or contact anyone yourself, and do not implement the missing
step another way while the issue is open.
