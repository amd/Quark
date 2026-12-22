.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

Writing Quark Agent Skills
==========================

This page is for the authors of Quark's agent skills: the rules a skill follows, how it ships a
``quark-cli`` command, and how CI checks it. How to install and use the skills, and what each needs
at runtime, is in the user guides for :doc:`PyTorch <pytorch/agent_skills_torch>` and
:doc:`ONNX <onnx/agent_skills_onnx>`.

The repository's ``skills/`` directory is the canonical, product-owned source of the skills. Claude
Code, Codex and Cursor all use the same entries:

* Each ``skills/quark-*`` directory is one skill.
* ``.claude/skills/<name>/SKILL.md`` (Claude Code) and ``.agents/skills/<name>/SKILL.md`` (Codex,
  Cursor) are discovery adapters. Each repeats only the canonical ``name`` and ``description`` and
  forwards to the canonical entry; ``test/test_for_ci/test_agent_skills_layout.py`` fails if they
  drift.
* The ``amd-quark`` wheel excludes each skill's ``evals/`` directory. Run skill evaluations from
  a source checkout. ``quark-skills install`` copies each bundled directory that contains a ``SKILL.md``.

Skills for authors
------------------

Two skills write code into this repository rather than serve a user's model, so they need a
writable checkout of it:

* ``quark-skill-creator`` authors or restructures a skill directory here.
* ``quark-create-shapeshifter-pass`` authors a ShapeShifter graph pass in Quark's source.

Authoring rules
---------------

Use ``quark-skill-creator`` to author or restructure a skill. The public catalog requirements are in
``skills/amd-skills-requirements.md``.

* **Name and place.** ``skills/<name>/SKILL.md``, flat. Names are lowercase kebab-case:
  ``quark-<verb>`` for shared skills, ``quark-<torch|onnx>-<verb>`` for backend-specific ones.
* **Required files.** ``SKILL.md``, ``skill-card.md`` (with ``Description``, ``Owner``, and
  ``License``), and ``evals/evals.json``. Frontmatter carries only ``name`` (equal to the directory
  name) and ``description``.
* **Self-contained.** Everything the instructions use at runtime (references, contracts, helpers,
  license material) lives in the skill directory, and no skill delegates to another. Record
  repository paths you checked against under a ``## Provenance`` heading; they are maintainer
  records, not runtime dependencies.
* **Safety gates.** Every skill follows the :ref:`agent-skills-safety-gates`.
* **A quark-cli command (optional).** See :ref:`agent-skills-cli-command`.
* **Artifacts.** ``SKILL.md`` defines its outputs, and their schemas live under
  ``references/contracts/``. Resolve a schema from the producing skill's own directory: files such
  as ``model_analysis.json`` exist in several skills with backend-specific fields.
* **Adding a skill.** Add the entry and its two discovery adapters, then document it where its
  users look: a Torch skill in the PyTorch guide (``docs/source/pytorch/agent_skills_torch.rst``),
  an ONNX skill in the ONNX guide (``docs/source/onnx/agent_skills_onnx.rst``), each with its
  purpose and its runtime requirements; a skill for both backends in both guides; a skill that
  writes into this repository under `Skills for authors`_ on this page.

.. _agent-skills-cli-command:

A quark-cli command for a skill
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A skill can expose its helpers as commands, ``quark-cli skill <name>-<command>`` (see
:ref:`quark-cli-skill`), with a ``cli/`` directory in its own directory, so the commands are copied
with the skill. Each command is one folder of ``cli/``:

.. code-block:: text

   skills/<name>/
     SKILL.md, scripts/, ...      # unchanged; the scripts stay runnable alone
     cli/pyproject.toml           # the commands' environment, with [tool.quark-cli] own-environment saying why
     cli/uv.lock                  # generated with `uv lock` in cli/
     cli/<command>/recipe.py      # recipe = Recipe(name="<name>-<command>", ...); run() does `from ...scripts import ...`

* ``recipe.py`` follows the rules of every recipe (see :doc:`quark_cli_recipes`), which
  ``test/test_for_cli/lint`` checks: its module docstring says what the command does, and its
  ``run()`` imports the skill's own scripts with ``from ...scripts import ...`` (the skill's
  directory is mounted as a package of its own, ``quark_skill_<name>_<hash of its path>``, so
  ``cli/``, the command folders and ``scripts/`` need no ``__init__.py``). Its name is the skill's
  name and the folder's, joined by a dash. The folder is a Python identifier, and its underscores
  become dashes in the name, as for recipes: ``cli/say_hello/`` is ``<name>-say-hello``, and a
  ``cli/say-hello/`` folder is not a command (the lint in ``test/test_for_cli/lint`` reports it).
* ``pyproject.toml`` + ``uv.lock`` in ``cli/`` are the pinned environment the skill's commands
  share; a command that cannot share it ships its own pair in its folder, as a recipe can. It
  follows the rules of every recipe's environment (see :doc:`quark_cli_recipes`): it lists Quark's own
  requirements, ``requirements.txt`` as it is, so the lock holds what the Quark it ships in needs, or
  pins an ``amd-quark`` release when the command is frozen. Development does not use it:
  ``--no-venv`` or ``--venv PATH`` runs a command in the developer's own environment.
* The command is documented in the Quark CLI guide, ``docs/source/quark_cli.rst``, under
  :ref:`quark-cli-skill`, not in a Markdown file in ``cli/``. ``SKILL.md`` tells the agent when and
  how to use it.
* The instructions keep working without the command: an ``amd-quark`` without the ``skill``
  subcommand still runs the scripts. Use the command only when
  ``quark-cli skill <name>-<command> --describe --format json`` exits ``0``.
* The command runs in its pinned environment by default, like any recipe. Building it installs
  packages, so the skill asks the user first and adds ``--yes`` only after the user approves; it
  runs with ``--no-venv`` only when the user asks to use the current environment.

``skills/quark-torch-ptq/cli/validate`` is the first such command, ``quark-cli skill quark-torch-ptq-validate``.

.. _agent-skills-safety-gates:

Safety gates
------------

Every skill follows these; a skill's own checkpoints add to them and never waive them. The user
guides tell users what to expect from them.

#. Establish the goal, inputs, target environment, and whether the user wants planning, execution,
   or both.
#. Before cost or mutation, show the assumptions, risks, exact commands, affected paths, and
   expected outputs.
#. Get explicit approval before package or environment changes, destructive or overwriting writes,
   heavy quantization or evaluation, generated scripts or source, and process control. Approval
   covers only what was shown; reconfirm any deviation, added mutation, or destructive cleanup.
#. Read-only inspection within scope needs no approval. Never infer success from an exit code
   alone; report observed outputs.
#. When blocked, report the reason and evidence, propose the smallest safe fix, and name the step to
   resume from.

Skill-specific checkpoints live in each ``SKILL.md``, for example the four checkpoints of
``quark-torch-ptq`` and the compute-mode gate of ``quark-install``. For ``quark-torch-quant-perf``,
an explicit request to run a concrete workflow, with the exact command shown, is the launch
approval.

Validation and CI
-----------------

Run the mechanical checks before opening a PR:

.. code-block:: bash

   python3 skills/quark-skill-creator/scripts/validate_skill.py skills/quark-*

The ``.github/workflows/amd-skills-checks.yml`` workflow grades the skills with
`Skillscope <https://github.com/amd/skillscope>`_. Routing and Behavioral run an agent on Claude and
spend model tokens, so they do not run on pull requests:

.. list-table::
   :header-rows: 1
   :widths: 12 40 24 12 12

   * - Check
     - What it grades
     - Pull request and merge queue
     - Weekly (Monday, ``main``)
     - By hand
   * - Structural
     - Every ``skills/quark-*``: frontmatter, required files, skill card, eval dataset, local links.
       No model, free.
     - Yes, when ``skills/``, the Skillscope workflow, or its container action changes; blocks merge
     - Yes
     - Yes
   * - Routing
     - Every ``skills/quark-*`` installed together: each prompt in their ``evals.json`` must fire
       the right skill, or none.
     - No
     - Yes
     - Yes
   * - Behavioral
     - Each graded skill runs its cases end to end. Report only for now.
     - No
     - Yes
     - Yes

Routing puts every skill in one room and must score 100%, so a new skill is graded against all the
others with no workflow change, and one whose description overlaps an existing skill fails Routing
for both.

Grade a skill change before it merges
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A pull request that changes a skill gets only Structural; the weekly run grades it after the merge.
When a change can affect routing or behavior (a new skill, a new ``description``, new eval cases),
grade it on your branch before the merge:

#. Push your branch.
#. **Actions → AMD Skills Checks → Run workflow**, pick your branch, **Run workflow**. Or, from your
   clone:

   .. code-block:: bash

      gh workflow run amd-skills-checks.yml --ref <your-branch>

#. It grades every skill, Structural, Routing and Behavioral, in about 30 minutes. Each run spends
   model tokens, so run it once the skill content is final, not on every push.
#. Read the results in the run's job summaries, or download the ``skills-routing`` and
   ``skills-behavioral-<skill>`` artifacts (reports and logs). Link the run in your pull request.

Running the PR pipeline (``PR check pipelines``) by hand does not grade Routing or Behavioral; only
running **AMD Skills Checks** does. Try Routing locally first (see below): it costs the same tokens,
but you can run one case with ``--only <case-id>``.

The agent sometimes answers a prompt itself instead of loading the skill, so a case can miss on one
run and pass on the next. Routing therefore runs the cases that missed once more, and fails if any
misses again or if more than five missed. A case that misses on every run points to a real
problem. A positive should name AMD Quark and the model format. Avoid general questions the agent
can answer from memory and tasks a short script can do, such as diffing two JSON files: in both
cases the agent tends to skip the skill.

Behavioral covers ``quark-install``, ``quark-onnx-accuracy-tuning``, ``quark-onnx-autosearch-pro``,
``quark-onnx-ptq``, and ``quark-torch-ptq``. To add a skill, in ``amd-skills-checks.yml``:

#. In the ``check-paths`` filters, add one named after the skill, listing ``skills/<name>/**`` and
   the same workflow, action, and script paths the existing skill filters list.
#. Add it to the list the scheduled and manual runs grade, in the ``Select what to grade`` step.
#. Add it to the ``skills:`` input of the Behavioral job.

Write evals that hold up in CI:

* **false means no skill fires.** Routing installs every skill together, so a
  ``skill_should_trigger: false`` case passes only if none of them fires. A prompt that belongs to
  another Quark skill goes in that skill's ``evals.json`` as ``true``. Write this skill's negatives
  as near misses that no Quark skill handles, such as the same task done with another toolkit.
* **Give the agent its inputs.** The agent starts in an empty workspace holding only the skill. Put
  small inputs, such as versions or a list of filenames, in the prompt. When a case needs a real
  file, ship a small one under ``evals/files/<name>/`` and set the case's ``workspace``. Only
  Behavioral stages that directory; in Routing the file is absent, so confirm there that the agent
  loads the skill before it looks for the file.
* **Prefer deterministic graders.** Use ``logs_contain`` and ``files_exist`` for literal facts.
  Keep each ``expected_behavior`` / ``unexpected_behavior`` to one short, unconditional statement.
  The judge sees only the first 1500 characters of the final reply, 4000 characters of tool
  traffic, and the workspace files.
* **Assert a literal only the agent can produce.** The transcript holds the skill's own text and
  every file the agent reads, but not the prompt. ``logs_contain`` proves something only for a
  string found in neither the skill nor a fixture, such as a command the agent has to compose.
* **Check artifact contents in evals/hooks.py.** ``files_exist`` passes for any file with the right
  name, including one the fixture supplied. Give a case that produces a contract artifact a
  ``check()`` that validates it against ``references/contracts/`` and fails on a missing or invalid
  file, as ``quark-install`` and ``quark-torch-ptq`` do. To reach a later checkpoint unattended,
  ship the earlier, already confirmed artifacts in the ``workspace`` and list only the produced one
  under ``files_exist``. Cover the hook in ``test/test_for_ci/test_agent_skill_eval_hooks.py``.
* **Stop at the approval checkpoint.** The agent runs unattended with permissions bypassed, so a
  case must end before any install, download, quantization, evaluation, or serving.
* **State the environment you assume.** Every check runs in a Quark CI container, unattended and as
  root. Routing runs without a GPU; Behavioral gets one AMD GPU. If a case needs a GPU or an
  installed package, say so in the prompt.
* **Mind the time budget.** Behavioral runs the cases of a skill one after another, about a minute
  each, and stops after 30 minutes without writing a report.

To reproduce a CI result, use the workflow's Skillscope tag (not the unrelated ``skillscope``
package on PyPI) and the ``claude`` CLI version pinned by the ``claude-code-version`` input of the
``.github/actions/run_skillscope_in_container`` action. Routing and Behavioral also need model
access (``ANTHROPIC_API_KEY``, plus ``ANTHROPIC_BASE_URL`` and ``ANTHROPIC_CUSTOM_HEADERS`` for the
AMD LLM Gateway):

.. code-block:: bash

   SKILLSCOPE="uvx --from git+https://github.com/amd/skillscope@v0.1.3 skillscope"
   $SKILLSCOPE structural --skills-dir 'skills/quark-*' \
     --skill-files skill-card.md --skill-sections Description,Owner,License
   $SKILLSCOPE routing --skills-dir 'skills/quark-*' --min-accuracy 1 \
     --routing-room "$(find skills -mindepth 1 -maxdepth 1 -type d -name 'quark-*' -printf '%f\n' | sort | paste -sd, -)"
   $SKILLSCOPE behavioral \
     --skills-dir skills/quark-install,skills/quark-onnx-accuracy-tuning,skills/quark-onnx-autosearch-pro,skills/quark-onnx-ptq,skills/quark-torch-ptq \
     --skill quark-install --only <case-id>

Before a release, re-read each changed skill against the files under its ``## Provenance`` heading
and fix any drift. Claims must be backed by the repository or by observed behavior of an installed
Quark; mark anything else unverified.
