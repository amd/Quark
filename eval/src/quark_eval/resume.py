# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Resume: each workload's record, written as it runs, and what a rerun does with it.

The orchestrator writes ``<output_dir>/workloads/<id>/quark_eval_workload.yaml`` for every
workload it runs: with status ``running`` before the workload starts, then again with its final
status and its ``BackendRun``, each time atomically (a temporary file, then a rename). A rerun
in the same ``output_dir`` reads them, when it is planned (:py:meth:`Resume.check`) and again when
it starts (:py:meth:`Resume.reread`: a plan may be run later than it was made, or twice):

- a workload whose record says ``completed`` is not run again; its run is reused;
- one whose record says ``failed`` or ``interrupted``, or still ``running`` (the earlier attempt
  was cut), runs again in its emptied directory (the earlier attempt's ``_logs`` kept as
  ``_logs.1``), and its new record says why (``rerun_of``);
- one with no record runs; its directory, if any, holds files nothing vouches for and is cleared;
- a ``completed`` workload whose config or ran-from differs from this run's stops the run,
  naming the difference: discarding a result takes consent, given as ``fresh`` (``--fresh``),
  which runs the workloads it names from scratch whatever they did earlier.

What makes two runs of a workload the same is ``WorkloadKey.config_hash()``: the workload
(backend, tasks, args, ``extra_args``, env) and the service it uses (engine, model, runtime),
after the overrides, without its ``id``, the service's name, ``output_dir`` and secrets. Next to
it, ``WorkloadKey.ran_from`` is what the workload and its server run from as far as the plan
knows it: a backend's venv, named after its lock's digest, or the interpreter that replaces it;
the same for a server run from an interpreter (a server's image is in its service's config).
Neither says where anything is: the same ``output_dir`` spelled another way, moved or copied, or
used with another cache directory, is resumed. Not detected: a dataset that changed upstream
(unless pinned), an image tag re-pointed at another image, and another quark-eval that builds
another command from the same config.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .config import API_VERSION, EvalRequest, ServiceGraph, Workload
from .errors import ConfigError, FreshUnusedWarning, MovedOutputDirWarning, QuarkEvalWarning
from .overrides import Secrets
from .result import BackendRun, RunStatus

if TYPE_CHECKING:
    from .extensions import ExtensionManifest
    from .planning import PlannedWorkload
    from .servers import LaunchedServers

log = logging.getLogger("quark_eval")

RECORD_FILE = "quark_eval_workload.yaml"

FINISHED = RunStatus.COMPLETED
"""The one status a rerun does not run again."""

RUNNING: Literal["running"] = "running"
"""A record's status while its workload runs; found by a rerun, the attempt was cut."""

RecordStatus = RunStatus | Literal["running"]
"""A record's status: ``running``, then its run's (:py:class:`~quark_eval.result.RunStatus`)."""


class WorkloadRecord(BaseModel):
    """What ``workloads/<id>/quark_eval_workload.yaml`` holds: the workload's key and, once it
    finished, its run as the result has it. Written by the orchestrator only, never by a backend
    or a container."""

    model_config = ConfigDict(extra="forbid")
    api_version: str = API_VERSION
    id: str
    status: RecordStatus
    """``running`` while the workload runs; then its run's status."""
    config_hash: str
    config: dict[str, Any]
    """The workload and its service as hashed: what a mismatch is told from."""
    ran_from: dict[str, str] = Field(default_factory=dict)
    output_dir: str
    secrets: list[str] = Field(default_factory=list)
    """The secret fields that were set, by name only: neither stored nor hashed."""
    rerun_of: RunStatus | None = None
    """The status of the earlier attempt this one replaced: ``failed``, or ``interrupted`` (a
    ``running`` record found by a rerun is an attempt that was cut, so it counts as ``interrupted``)."""
    started: str | None = None
    finished: str | None = None
    machine: dict[str, Any] | None = None
    """The machine the workload ran on, as the result's ``provenance.machine`` records it; a rerun
    that reuses the run shows it as ``reused_from.machine``. None when the run did not read this
    machine (its models all run elsewhere)."""
    run: BackendRun | None = None

    FILE: ClassVar[str] = RECORD_FILE

    @staticmethod
    def now() -> str:
        """The time a record says something happened: UTC, to the second (ISO 8601)."""
        return datetime.now(UTC).isoformat(timespec="seconds")

    @classmethod
    def path(cls, workdir: Path) -> Path:
        """Where the record of the workload that runs in ``workdir`` is."""
        return workdir / cls.FILE

    @classmethod
    def load(cls, workdir: Path) -> WorkloadRecord | None:
        """Read the record in ``workdir``.

        Args:
            workdir: The workload's working directory.

        Returns:
            The record; None when there is none.

        Raises:
            ConfigError: when the file is there but is not a record: it is never replaced
                unread, so the run stops and names it.
        """
        path = cls.path(workdir)
        if not path.is_file():
            return None
        try:
            return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        except (yaml.YAMLError, ValidationError) as exc:
            raise ConfigError(
                f"{path} is not a workload record quark-eval can read ({exc}); remove it to rerun"
            ) from exc

    def write(self, workdir: Path) -> Path:
        """Write it atomically: a reader sees the old record or the new one, never part of one.

        Args:
            workdir: The workload's working directory; created when it is not there.

        Returns:
            The record's path.
        """
        workdir.mkdir(parents=True, exist_ok=True)
        path = self.path(workdir)
        text = yaml.safe_dump(self.model_dump(mode="json", exclude_none=False), sort_keys=False, width=100)
        fd, tmp = tempfile.mkstemp(dir=workdir, prefix=f".{self.FILE}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())  # on disk before the rename, so a crash leaves the old record or the new
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return path


@dataclass(frozen=True)
class WorkloadKey:
    """What identifies one workload's evaluation, whatever its ``id`` or ``output_dir``."""

    config: dict[str, Any]
    secrets: tuple[str, ...]
    ran_from: dict[str, str]
    image_id: str | None = None
    """The id of the image the workload's server would start from now, as this machine has it
    (``ServerRuntime.local_image_id``); None when its server runs no image, or the image is not here.
    Compared with the one a finished run's server recorded; neither hashed nor recorded as ran-from:
    it is known only where the image is."""
    backend_image_id: str | None = None
    """The same for the image the workload's backend runs in (``workloads[].runtime: {kind: docker}``,
    ``DockerImage.local_id``): compared with the ``image_id`` its finished run recorded in
    ``provenance.environment``."""
    dependency_images: dict[str, str] = field(default_factory=dict)
    """The same, for each launched service the workload's service depends on, by service name;
    compared with the ``image_id`` the finished run recorded in ``provenance.depends_on``."""

    _UNSET: ClassVar[object] = object()

    @classmethod
    def of(
        cls,
        request: EvalRequest,
        wl: Workload,
        ran_from: Mapping[str, str] | None = None,
        image_id: str | None = None,
        backend_image_id: str | None = None,
        dependency_images: Mapping[str, str] | None = None,
    ) -> WorkloadKey:
        """Build the key of one workload.

        Args:
            request: The request as configured, before any endpoint is filled in.
            wl: The workload, one of ``request``'s.
            ran_from: What it and its server run from (:py:meth:`ran_from_of`).
            image_id: The image its server would start from now (:py:attr:`image_id`).
            backend_image_id: The image its backend would run in now (:py:attr:`backend_image_id`).
            dependency_images: The images its service's dependencies would start from now
                (:py:attr:`dependency_images`).

        Returns:
            The key: the workload and its service without ``id``, the service's name and secrets,
            and every service its service depends on, directly or through another
            (``depends_on``, by name): a dependency can shape the results too.
        """
        workload = wl.model_dump(mode="json", by_alias=True, exclude_none=True)
        workload.pop("id", None)
        workload.pop("service", None)
        svc = request.service_for(wl)
        config: dict[str, Any] = {"workload": workload}
        if svc is not None:
            config["service"] = svc.model_dump(mode="json", by_alias=True, exclude_none=True)
        name = request.service_name_for(wl)
        needs = ServiceGraph.of(request.services).needs(name) if name is not None else []
        if needs:  # left out when there are none, so a config without depends_on hashes as before
            config["depends_on"] = {
                needed: request.services[needed].model_dump(mode="json", by_alias=True, exclude_none=True)
                for needed in needs
            }
        secrets = Secrets.drop(config)
        return cls(
            config, tuple(secrets), dict(ran_from or {}), image_id, backend_image_id, dict(dependency_images or {})
        )

    @staticmethod
    def ran_from_of(
        planned: PlannedWorkload,
        servers: LaunchedServers | None,
        service: str | None,
        manifest: ExtensionManifest | None = None,
    ) -> dict[str, str]:
        """What ``planned`` and the server it launches run from, as the plan knows it: quark-eval's
        venv, by its name (which carries its lock's digest, and not where the cache is), or the
        interpreter that replaces it.

        Args:
            planned: The workload.
            servers: The servers the run launches; None when it launches none.
            service: The name of the service ``planned`` uses; None when it uses none.
            manifest: The run's ``ext`` bundle; None when it has none.

        Returns:
            ``backend``; ``server`` when the workload's server runs from an interpreter; and
            ``extensions``, the bundle's digest, when the run has an ``ext`` bundle (an edited
            bundle is another evaluation, as the core pins it for every workload).
        """
        env = planned.interpreter
        venv = env.managed_venv
        found = {"backend": f"venv {venv.path.name}" if venv is not None else f"interpreter {env.python}"}
        server = servers.get(service) if servers else None
        # A server's image is part of its service's config, hashed already; what a server run from an
        # interpreter runs in is not.
        server_from = server.ran_from() if server is not None else None
        if server_from is not None:
            found["server"] = (
                f"venv {server_from.venv.path.name}" if server_from.venv else f"interpreter {server_from.python}"
            )
        for needed in servers.depends_on_servers(service) if servers else []:
            needed_from = needed.ran_from()
            if needed_from is not None:
                found[f"dependency {needed.name}"] = (
                    f"venv {needed_from.venv.path.name}" if needed_from.venv else f"interpreter {needed_from.python}"
                )
        if manifest is not None:
            found["extensions"] = f"bundle sha256:{manifest.digest()}"
        # TODO(QUARK-1946): the command is not compared, so another quark-eval version that builds
        # another command from the same config reuses the old run; its hash holds run-local paths.
        return found

    @staticmethod
    def hash(config: Mapping[str, Any]) -> str:
        """Hash ``config`` in canonical JSON, as ``EvalRequest.config_hash`` does.

        Args:
            config: What to hash; JSON values only.

        Returns:
            ``sha256:<hex>``.
        """
        canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return f"sha256:{hashlib.sha256(canonical.encode()).hexdigest()}"

    @property
    def config_hash(self) -> str:
        return self.hash(self.config)

    def changes_since(self, earlier: WorkloadRecord) -> list[str]:
        """What differs between ``earlier``'s config and ran-from and this key's.

        Args:
            earlier: The record an earlier run left.

        Returns:
            ``path: before → now`` for every config leaf that differs (``workload.`` dropped from
            the path), then every ran-from that differs; empty when nothing does.
        """
        old, new = self._flat(dict(earlier.config)), self._flat(dict(self.config))
        found = []
        for key in sorted(old.keys() | new.keys()):
            before, now = old.get(key, self._UNSET), new.get(key, self._UNSET)
            if before != now:
                found.append(f"{key.removeprefix('workload.')}: {self._show(before)} → {self._show(now)}")
        was, now_from = earlier.ran_from, self.ran_from
        found += [
            f"its {key} runs from {now_from.get(key, '(none)')}, not {was.get(key, '(none)')}"
            for key in sorted(was.keys() | now_from.keys())
            if was.get(key) != now_from.get(key)
        ]
        server = (earlier.run.provenance.get("server") or {}) if earlier.run is not None else {}
        ran_image = server.get("image_id")
        if self.image_id is not None and ran_image is not None and ran_image != self.image_id:
            image = server.get("image", "its image")
            found.append(f"its server's image {image} is {self.image_id} on this machine now, not {ran_image}")
        environment = (earlier.run.provenance.get("environment") or {}) if earlier.run is not None else {}
        ran_backend_image = environment.get("image_id")
        if self.backend_image_id is not None and ran_backend_image not in (None, self.backend_image_id):
            image = environment.get("image", "its image")
            found.append(
                f"its backend's image {image} is {self.backend_image_id} on this machine now, not {ran_backend_image}"
            )
        recorded = (earlier.run.provenance.get("depends_on") or {}) if earlier.run is not None else {}
        for needed, now_image in sorted(self.dependency_images.items()):
            record = recorded.get(needed) or {}
            ran = record.get("image_id")
            if ran is not None and ran != now_image:
                image = record.get("image", "its image")
                found.append(f"its dependency {needed}'s image {image} is {now_image} on this machine now, not {ran}")
        return found

    @classmethod
    def _flat(cls, value: Any, prefix: str = "") -> dict[str, Any]:
        if isinstance(value, dict) and value:
            out: dict[str, Any] = {}
            for key, item in value.items():
                out.update(cls._flat(item, f"{prefix}.{key}" if prefix else str(key)))
            return out
        return {prefix: value}

    @classmethod
    def _show(cls, value: Any) -> str:
        return "(not set)" if value is cls._UNSET else json.dumps(value, ensure_ascii=False)


@dataclass
class Entry:
    """One workload of the run, with its record from an earlier run in the same ``output_dir``."""

    id: str
    workdir: Path
    key: WorkloadKey
    earlier: WorkloadRecord | None
    fresh: bool = False
    """Asked to run again from scratch (``--fresh``), whatever it did earlier."""
    started: str | None = None

    @property
    def reuse(self) -> bool:
        """Finished earlier, with this config, and not asked to run fresh: not run again."""
        return self.earlier is not None and self.earlier.status == FINISHED and not self.fresh

    @property
    def unvouched(self) -> bool:
        """Its directory holds files that no record says what they are."""
        return self.earlier is None and self.workdir.is_dir() and any(self.workdir.iterdir())

    @property
    def rerun_of(self) -> RunStatus | None:
        """The earlier attempt's status, when this run replaces one: a ``running`` record means the
        attempt was cut, so it counts as ``interrupted``."""
        if self.earlier is None or self.reuse:
            return None
        status = self.earlier.status
        return RunStatus.INTERRUPTED if status == RUNNING else RunStatus(status)

    def clear_unvouched(self) -> None:
        """Clear the directory when it holds files and no record says what they are."""
        if self.unvouched:
            log.info("clearing %s: no record says what it holds", self.workdir)
            shutil.rmtree(self.workdir)

    def clear(self, keep: str) -> None:
        """Empty the directory before the workload runs in it, so its backend finds nothing an
        earlier attempt left. The earlier attempt's ``keep`` directory (its logs) is kept as
        ``<keep>.1``, and the ones kept before it move up (``<keep>.1`` becomes ``<keep>.2``, and so
        on), so every earlier attempt's logs stay. A directory no record vouches for is cleared whole.

        Args:
            keep: The name of the directory in it that holds the workload's logs.
        """
        if self.unvouched:
            self.clear_unvouched()
            return
        if not self.workdir.is_dir():
            return
        generation = re.compile(rf"{re.escape(keep)}\.([1-9][0-9]*)")
        kept: dict[int, Path] = {}
        for path in self.workdir.iterdir():
            if (found := generation.fullmatch(path.name)) is not None:
                kept[int(found.group(1))] = path
            elif path.name != keep:
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                else:
                    path.unlink()
        logs = self.workdir / keep
        if logs.is_dir():
            for n in sorted(kept, reverse=True):
                kept[n].rename(self.workdir / f"{keep}.{n + 1}")
            logs.rename(self.workdir / f"{keep}.1")

    def record(
        self, status: RecordStatus, run: BackendRun | None, output_dir: str, machine: dict[str, Any] | None = None
    ) -> WorkloadRecord:
        return WorkloadRecord(
            id=self.id,
            status=status,
            config_hash=self.key.config_hash,
            config=self.key.config,
            ran_from=self.key.ran_from,
            output_dir=output_dir,
            secrets=list(self.key.secrets),
            rerun_of=self.rerun_of,
            started=self.started,
            finished=None if status == RUNNING else WorkloadRecord.now(),
            machine=machine,
            run=run,
        )


@dataclass
class Resume:
    """What a run does with the records an earlier run left in its ``output_dir``. Built at plan
    time (:py:meth:`check`), so a dry run says it too, and a mismatch stops the run before any work."""

    output_dir: Path
    entries: dict[str, Entry]
    left_alone: list[str] = field(default_factory=list)
    """Finished workloads of an earlier run that this config no longer has: kept, not run."""
    warnings: list[QuarkEvalWarning] = field(default_factory=list)
    machine: dict[str, Any] | None = None
    """The machine this run runs on (``provenance.machine``), which each record it writes keeps; set
    when the run starts, None when it does not read the machine."""

    @classmethod
    def check(
        cls,
        request: EvalRequest,
        planned: Sequence[PlannedWorkload],
        keys: Mapping[str, WorkloadKey],
        fresh: Fresh = False,
    ) -> Resume:
        """Read each workload's earlier record and decide what this run does with it.

        Args:
            request: The request being planned; its ``output_dir`` is where the records are.
            planned: Its workloads.
            keys: Each workload's key, by its ``id``.
            fresh: Run these workloads (by id; ``True``: all of them) from scratch, whatever an
                earlier run left: their records are neither reused nor checked.

        Returns:
            What the run does with each workload, and the warnings to issue.

        Raises:
            ConfigError: when a finished workload's config or ran-from differs from this run's,
                naming every difference; when a record cannot be read; when ``fresh`` names a
                workload the request does not have, or one that has not finished in ``output_dir``
                (it runs anyway, so naming it would change nothing).
        """
        ids = [p.id for p in planned]
        every = fresh is True
        named = list(ids if fresh is True else fresh or ())
        unknown = sorted(set(named) - set(ids))
        if unknown:
            raise ConfigError(f"--fresh {','.join(unknown)}: no such workload; ids: {', '.join(ids)}")
        out = Path(request.output_dir)
        entries = {
            p.id: Entry(p.id, p.workdir, keys[p.id], WorkloadRecord.load(p.workdir), fresh=p.id in named)
            for p in planned
        }
        unfinished = [i for i in named if (e := entries[i].earlier) is None or e.status != FINISHED]
        if every and named and len(unfinished) == len(named):
            resume = cls._decided(out, entries)
            resume.warnings.append(
                FreshUnusedWarning(f"--fresh: no workload has finished in {out}, so every one runs anyway")
            )
            return resume
        if unfinished and not every:
            raise ConfigError(
                f"--fresh {','.join(unfinished)}: not finished in {out}, so it runs anyway; leave it out of "
                "--fresh (it names only finished workloads to run again)"
            )
        return cls._decided(out, entries)

    def reread(self) -> Resume:
        """Decide again, on the records as they are now. A run does this when it starts: the plan
        it was given may be older than what is in ``output_dir`` (it was run once already, or
        another run finished there since), and what a record says finished is never run again
        or cleared because the plan did not know of it. The workloads asked to run fresh still are.

        Returns:
            A new ``Resume`` for the same workloads; nothing of it has started.

        Raises:
            ConfigError: as :py:meth:`check`.
        """
        entries = {
            entry.id: Entry(entry.id, entry.workdir, entry.key, WorkloadRecord.load(entry.workdir), fresh=entry.fresh)
            for entry in self.entries.values()
        }
        return self._decided(self.output_dir, entries)

    @classmethod
    def _decided(cls, out: Path, entries: dict[str, Entry]) -> Resume:
        """The body of :py:meth:`check`, for entries whose records were read."""
        mismatches, moved = [], []
        for entry in entries.values():
            earlier = entry.earlier
            if earlier is None or earlier.status != FINISHED or entry.fresh:
                continue
            changed = entry.key.changes_since(earlier)
            if changed:
                mismatches.append(
                    f"'{entry.id}' finished in {entry.workdir} with another config: "
                    + "; ".join(changed)
                    + f". To run it again, add --fresh {entry.id} (in Python, fresh=[{entry.id!r}])."
                )
            elif Resume.resolved(earlier.output_dir) != Resume.resolved(str(out)):
                moved.append(entry.id)
        if mismatches:
            raise ConfigError("\n".join(mismatches))
        warnings: list[QuarkEvalWarning] = []
        if moved:
            first = entries[moved[0]].earlier
            assert first is not None
            warnings.append(
                MovedOutputDirWarning(
                    f"{', '.join(moved)} finished in {first.output_dir}, now {out} (moved or copied): their runs are "
                    "reused, but the paths they record point to where they ran"
                )
            )
        workloads_dir = out / EvalRequest.WORKLOADS_DIR
        left_alone = sorted(
            path.parent.name for path in workloads_dir.glob(f"*/{RECORD_FILE}") if path.parent.name not in entries
        )
        return cls(out, entries, left_alone, warnings)

    @staticmethod
    def has_records(output_dir: Path) -> bool:
        """Whether an earlier run left a workload record in ``output_dir``."""
        return any((output_dir / EvalRequest.WORKLOADS_DIR).glob(f"*/{RECORD_FILE}"))

    @staticmethod
    def resolved(path: str) -> str:
        """``path`` as an absolute path with no links: how two spellings of a directory compare."""
        return str(Path(path).expanduser().resolve())

    def summary(self) -> str:
        """The line every run logs.

        Returns:
            What the run reuses, what it runs (and runs again), and what it leaves alone.
        """
        finished = [e.id for e in self.entries.values() if e.reuse]
        running = [e.id for e in self.entries.values() if not e.reuse]
        if not finished:
            return f"no earlier results in {self.output_dir}, running all {len(self.entries)}"
        line = f"resuming: {len(finished)} of {len(self.entries)} workloads finished in {self.output_dir}, "
        line += f"running {', '.join(running)}" if running else "nothing left to run"
        reran = [
            f"{e.id} ({'fresh' if e.fresh else f'{e.rerun_of} earlier'})" for e in self.entries.values() if e.rerun_of
        ]
        if reran:
            line += f"; again: {', '.join(reran)}"
        if self.left_alone:
            line += f"; not in this config, left alone: {', '.join(self.left_alone)}"
        return line

    @property
    def remaining(self) -> list[str]:
        """The workloads this run runs, in order."""
        return [e.id for e in self.entries.values() if not e.reuse]

    def replaced(self) -> list[str]:
        """What this run discards that is not a failed or cut-off attempt: finished workloads it
        runs fresh, and workload directories no record vouches for. Empty when it discards nothing."""
        found = []
        fresh = [
            e.id for e in self.entries.values() if e.fresh and e.earlier is not None and e.earlier.status == FINISHED
        ]
        if fresh:
            found.append(f"what {', '.join(fresh)} finished (--fresh)")
        unvouched = [str(e.workdir) for e in self.entries.values() if e.unvouched]
        if unvouched:
            found.append(f"the files in {', '.join(unvouched)}, which no workload record vouches for")
        return found

    @property
    def any_record(self) -> bool:
        """An earlier run left a workload record in ``output_dir``."""
        return bool(self.left_alone) or any(e.earlier is not None for e in self.entries.values())

    def reused_run(self, id: str) -> BackendRun:
        """The finished run of a workload, as the earlier run recorded it.

        Args:
            id: The workload's; one that is reused.

        Returns:
            A copy of the recorded run with ``reused_from`` set: the record's path, when the run
            finished, the ``output_dir`` it ran in, and ``stale_paths: true`` when that is not
            this run's (the directory was moved or copied).
        """
        earlier = self.entries[id].earlier
        assert earlier is not None and earlier.run is not None, "only a finished workload is reused"
        run = earlier.run.model_copy(deep=True)
        run.reused_from = {
            "record": str(WorkloadRecord.path(self.entries[id].workdir)),
            "finished": earlier.finished,
            "output_dir": earlier.output_dir,
        }
        if earlier.machine is not None:
            run.reused_from["machine"] = earlier.machine
        if Resume.resolved(earlier.output_dir) != Resume.resolved(str(self.output_dir)):
            run.reused_from["stale_paths"] = True
        return run

    def start(self, id: str, logs: str) -> None:
        """Before workload ``id`` runs: clear its directory, so its backend finds nothing an earlier
        attempt left (an earlier attempt's ``logs`` are kept, as ``<logs>.1``), and record it
        ``running``.

        Args:
            id: The workload's.
            logs: The name of the directory in it that holds its logs.
        """
        entry = self.entries[id]
        entry.clear(keep=logs)
        entry.started = WorkloadRecord.now()
        entry.record(RUNNING, None, self.resolved(str(self.output_dir)), self.machine).write(entry.workdir)

    def unstarted(self, id: str) -> None:
        """Before anything is written for a workload that will not start (its backend could not be
        prepared, its server was lost first): clear a directory nothing vouches for, as
        :py:meth:`start` does. What is then written there (what the run points to) stays.

        Args:
            id: The workload's.
        """
        self.entries[id].clear_unvouched()

    def finish(self, id: str, run: BackendRun) -> None:
        """After workload ``id`` ran, or could not start: record its run and status. One that
        never started has no ``started`` time.

        Args:
            id: The workload's.
            run: Its run, as the result has it.
        """
        entry = self.entries[id]
        entry.record(run.status, run, self.resolved(str(self.output_dir)), self.machine).write(entry.workdir)


Fresh = bool | Collection[str]
"""Which workloads to run from scratch: all (``True``), none (``False``), or these ids."""
