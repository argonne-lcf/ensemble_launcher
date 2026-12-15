import json
import os
import signal
import subprocess
import sys
import time
from typing import List, Optional, Tuple

import typer

from ensemble_launcher import EnsembleLauncher
from ensemble_launcher.config import LauncherConfig, SystemConfig

_PID_FILE = ".el_launcher.pid"  # before ./.el/ existed; `el stop` still reads it
_EL_DIR = ".el"  # per-cwd state of `el start`: pids and the mailbox pointer
_LAUNCHER_PID = os.path.join(_EL_DIR, "launcher.pid")
_BRIDGES_PID = os.path.join(_EL_DIR, "bridges.pid")
_MAILBOX_JSON = "mailbox.json"

el = typer.Typer()


def _load_system_config(system_config_file: Optional[str]) -> SystemConfig:
    try:
        with open(system_config_file, "r") as f:
            config_dict = json.load(f)
        return SystemConfig.model_validate(config_dict)
    except Exception as e:
        print(f"loading system configuration failed with exception {e}")
        print("Falling back to default local system configuration")
        return SystemConfig(name="local")


def _load_launcher_config(launcher_config_file: Optional[str]) -> Optional[LauncherConfig]:
    try:
        with open(launcher_config_file, "r") as f:
            config_dict = json.load(f)
        return LauncherConfig.model_validate(config_dict)
    except Exception as e:
        print(f"loading launcher configuration failed with exception {e}")
        print("Falling back to default launcher configuration")
        return None


@el.command()
def start(
    ensemble_file: str,
    system_config_file: Optional[str] = None,
    launcher_config_file: Optional[str] = None,
    nodes_str: Optional[str] = None,
    pin_resources: bool = True,
):
    """Launch an ensemble of tasks. In cluster mode, starts the launcher in the background and returns immediately."""
    system_config = _load_system_config(system_config_file)
    launcher_config = _load_launcher_config(launcher_config_file)
    nodes = nodes_str.split(",") if nodes_str else None

    launcher = EnsembleLauncher(
        ensemble_file=ensemble_file,
        system_config=system_config,
        launcher_config=launcher_config,
        Nodes=nodes,
        pin_resources=pin_resources,
    )

    if launcher_config is not None and launcher_config.cluster:
        launcher.start()
        pid = launcher._launcher_process.pid
        os.makedirs(_EL_DIR, exist_ok=True)
        with open(_LAUNCHER_PID, "w") as f:
            f.write(str(pid))
        print(f"Cluster launcher started (PID {pid}). Run 'el stop' to stop it.")
        if launcher_config.mailbox is not None:
            _start_bridges(launcher_config)
        return

    results = launcher.run()

    with open("results.json", "w") as f:
        json.dump(results.to_dict(), f, indent=2)


@el.command()
def stop():
    """Stop a running cluster launcher (its mailbox bridges first)."""
    for pid in _read_pids(_BRIDGES_PID):
        _terminate(pid, "bridge", timeout=30.0)
    _remove(_BRIDGES_PID)
    pids = _read_pids(_LAUNCHER_PID) or _read_pids(_PID_FILE)
    if not pids:
        print("No running cluster launcher found (no PID file).")
        raise typer.Exit(1)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
            print(f"Sent SIGTERM to launcher process (PID {pid}).")
        except ProcessLookupError:
            print(f"Process {pid} not found. It may have already exited.")
    _remove(_LAUNCHER_PID)
    _remove(_PID_FILE)
    if os.path.exists(os.path.join(_EL_DIR, "mailbox", "server.json")):
        print("The mailbox keeps running (queued tasks wait for the next `el start`); "
              "`el mailbox stop` stops it.")  # fmt: skip


def _read_pids(path: str) -> List[int]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [int(x) for x in f.read().split()]


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _alive(pid: int) -> bool:
    """Running, not just a zombie: a bridge's parent (`el start`, which blocks while the
    launcher runs) may not reap it, and a zombie still answers ``kill(pid, 0)``."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True,
                          text=True).stdout.strip()  # fmt: skip
    return bool(stat) and not stat.startswith("Z")


def _terminate(pid: int, what: str, timeout: float) -> None:
    """SIGTERM, wait up to ``timeout``, then SIGKILL."""
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    print(f"Sent SIGTERM to {what} process (PID {pid}).")
    deadline = time.monotonic() + timeout
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    if _alive(pid):
        os.kill(pid, signal.SIGKILL)
        print(f"Killed {what} process (PID {pid}).")


def _write_private(path: str, data: dict) -> None:
    """Write JSON readable only by the owner (the URL may hold the Redis password)."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f)
    os.chmod(path, 0o600)


def _ensure_mailbox_server(backend: str, data_dir: str) -> str:
    """The URL of the mailbox server kept in ``data_dir``, started first if it isn't up."""
    from ensemble_launcher.mailbox import create_mailbox_server

    server = create_mailbox_server(backend, data_dir)
    info = server.status()
    if info is None:
        info = server.start()
        print(f"Mailbox server ({info.backend}) started (PID {info.pid}, data in {info.dir}); "
              "`el mailbox stop` stops it.")  # fmt: skip
    return info.url


def _start_bridges(cfg: LauncherConfig) -> None:
    """Point ./.el/ and the checkpoint dir at the mailbox, then start one `el bridge` per
    ``mailbox.bridge_node_ids`` in its own session (it outlives this command)."""
    mb = cfg.mailbox
    url = mb.url or _ensure_mailbox_server(mb.backend, mb.dir)
    pointer = {"backend": mb.backend, "url": url, "checkpoint_dir": cfg.checkpoint_dir}
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    _write_private(os.path.join(cfg.checkpoint_dir, _MAILBOX_JSON), pointer)
    _write_private(os.path.join(_EL_DIR, _MAILBOX_JSON), pointer)
    os.makedirs(cfg.log_dir, exist_ok=True)
    pids = []
    for node in mb.bridge_node_ids:
        log = open(os.path.join(cfg.log_dir, f"bridge-{node}.log"), "a")
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "ensemble_launcher.cli",
                "bridge",
                "--mailbox",
                url,
                "--checkpoint-dir",
                cfg.checkpoint_dir,
                "--node",
                node,
                "--max-attempts",
                str(mb.max_attempts),
                "--heartbeat",
                str(mb.heartbeat_s),
                "--dead-after",
                str(mb.dead_after_s),
            ],  # fmt: skip
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        log.close()
        pids.append(proc.pid)
        print(f"Mailbox bridge for {node} started (PID {proc.pid}).")
    with open(_BRIDGES_PID, "w") as f:
        f.write("\n".join(str(p) for p in pids))


@el.command()
def profile(
    checkpoint_dir: str = typer.Option(..., help="The run's LauncherConfig.checkpoint_dir"),
    node: List[str] = typer.Option(
        ["main"], help="Node-id glob to profile; repeat for several, e.g. --node 'main.m2*'"
    ),
    output_dir: str = typer.Option("profiles", help="Shared directory for the traces"),
    rate: int = typer.Option(100, help="Samples per second"),
    native: bool = typer.Option(False, help="Include C frames"),
    gil: bool = typer.Option(False, help="Keep only samples of threads holding the GIL"),
    idle: bool = typer.Option(True, help="Keep samples of idle threads"),
    duration: Optional[int] = typer.Option(
        None, help="Seconds to record; default until nodes exit"
    ),
    wait_timeout: float = typer.Option(120.0, help="Seconds to wait for the nodes to checkpoint"),
    pyspy: Optional[str] = typer.Option(None, help="py-spy executable (default: from PATH)"),
):
    """Attach py-spy to running orchestrator nodes, found through their checkpoints.

    Run it inside the job once the launcher is up. Each matched node's trace is written when
    the node exits, or when this command is interrupted. Merge them with
    `python -m ensemble_launcher.profiling.merge_traces`.
    """
    from ensemble_launcher.profiling import PySpyProfiler

    profiler = PySpyProfiler(
        checkpoint_dir,
        nodes=node,
        output_dir=output_dir,
        rate=rate,
        idle=idle,
        gil=gil,
        native=native,
        duration=duration,
        pyspy=pyspy,
        wait_timeout=wait_timeout,
    )
    started = profiler.start()
    for session in profiler.sessions:
        status = "attached" if session.error is None else f"FAILED: {session.error}"
        print(f"{session.node.node_id} ({session.node.hostname}, pid {session.node.pid}): {status}")
    if not started:
        raise typer.Exit(1)

    # A batch scheduler stops a job step with SIGTERM; treat it like Ctrl-C so traces flush.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        profiler.wait()
    except KeyboardInterrupt:
        print("Stopping py-spy sessions...")
        profiler.stop()
    print(f"Traces in {profiler.output_dir}")


# --------------------------------------------------------------------------- #
#  Mailbox commands: el submit / run / status / wait / result / ls / cancel /   #
#  bridge. See ideas/04-mailbox.md.                                              #
# --------------------------------------------------------------------------- #

_MAILBOX_OPT = typer.Option(
    None, "--mailbox", envvar="EL_MAILBOX", help="Mailbox URL, e.g. redis://host:6379/0"
)
_CKPT_OPT = typer.Option(
    None, "--checkpoint-dir", envvar="EL_CHECKPOINT_DIR",
    help="A cluster's checkpoint dir: its mailbox.json names the mailbox",
)  # fmt: skip


def _mailbox_url(mailbox: Optional[str], checkpoint_dir: Optional[str]) -> str:
    """--mailbox / $EL_MAILBOX, else the checkpoint dir's mailbox.json, else ./.el/'s."""
    if mailbox:
        return mailbox
    paths = [os.path.join(checkpoint_dir, _MAILBOX_JSON)] if checkpoint_dir else []
    paths.append(os.path.join(_EL_DIR, _MAILBOX_JSON))
    for path in paths:
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)["url"]
    print("No mailbox: pass --mailbox URL or --checkpoint-dir DIR (or set EL_MAILBOX), or "
          "run from the directory of `el start`.", file=sys.stderr)  # fmt: skip
    raise typer.Exit(2)


def _open_mailbox_client(mailbox: Optional[str], checkpoint_dir: Optional[str]):
    from ensemble_launcher.mailbox import create_mailbox_client

    return create_mailbox_client(_mailbox_url(mailbox, checkpoint_dir))


def _parse_env(env: List[str]) -> dict:
    out = {}
    for item in env:
        if "=" not in item:
            print(f"--env expects KEY=VALUE, got {item!r}", file=sys.stderr)
            raise typer.Exit(2)
        k, v = item.split("=", 1)
        out[k] = v
    return out


def _load_callable(spec: str):
    """The function ``--call`` names, ``module:function`` (``function`` may be dotted, e.g.
    ``Class.method``), imported here with this directory on the path. It is pickled by
    reference (module and name), so it must be importable where the task runs too: an
    installed package, or a module on the cluster's ``PYTHONPATH``. Checked here: a function
    that can't be pickled by reference (a lambda, a nested function) is refused."""
    import importlib
    import pickle

    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        print(f"--call expects MODULE:FUNCTION, got {spec!r}", file=sys.stderr)
        raise typer.Exit(2)
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    try:
        fn = importlib.import_module(module_name)
        for part in attr.split("."):
            fn = getattr(fn, part)
    except (ImportError, AttributeError, SyntaxError) as e:
        print(f"--call {spec}: {e}", file=sys.stderr)
        raise typer.Exit(2) from None
    if not callable(fn):
        print(f"--call {spec}: not callable", file=sys.stderr)
        raise typer.Exit(2)
    try:
        pickle.dumps(fn)
    except (pickle.PicklingError, AttributeError, TypeError) as e:
        print(f"--call {spec}: can't be imported by name where it runs: {e}", file=sys.stderr)
        raise typer.Exit(2) from None
    return fn


def _call_value(text: str):
    """One --call argument: JSON if it parses (``3``, ``0.5``, ``[1, 2]``, ``"a"``), else
    the text itself."""
    try:
        return json.loads(text)
    except ValueError:
        return text


def _call_arguments(words: List[str]) -> Tuple[tuple, dict]:
    """``3 y=2 [1,2]`` -> ``((3, [1, 2]), {"y": 2})``: ``NAME=VALUE`` (NAME an identifier)
    is a keyword argument, anything else positional."""
    args, kwargs = [], {}
    for w in words:
        k, sep, v = w.partition("=")
        if sep and k.isidentifier():
            kwargs[k] = _call_value(v)
        else:
            args.append(_call_value(w))
    return tuple(args), kwargs


def _abs(path: str, here: str) -> str:
    """``os.path.abspath(path)`` against ``here`` (the cwd, read once per command: a
    ``getcwd`` per task was a third of ``el submit-batch``'s time on macOS)."""
    return os.path.normpath(os.path.join(here, path))


def _default_output_files(task, here: str, batch: str, row: int) -> None:
    """A command's output files, where not given: ``./.el/out/{batch}.{row}.out|err``."""
    out_dir = os.path.join(here, _EL_DIR, "out")
    task.stdout_file = task.stdout_file or os.path.join(out_dir, f"{batch}.{row}.out")
    task.stderr_file = task.stderr_file or os.path.join(out_dir, f"{batch}.{row}.err")


def _build_task(fn, words: List[str], nnodes: int, ppn: int, ngpus: float, env: dict,
                cwd: Optional[str], name: str, tag: Optional[str],
                executor: Optional[str], stdout: Optional[str], stderr: Optional[str],
                here: str, batch: str, row: int):  # fmt: skip
    """The Task at row ``row`` of batch ``batch``: ``fn(*args, **kwargs)`` from ``words``
    when ``fn`` is given (--call), else the command ``words``; named ``name``. Runs in
    ``cwd`` (default here); a command's output goes to ``stdout`` / ``stderr`` (default
    ``./.el/out/{batch}.{row}.out|err``); paths made absolute against ``here``, the cwd."""
    from ensemble_launcher.orchestrator.cluster_client import make_task

    common = dict(
        nnodes=nnodes,
        ppn=ppn,
        ngpus_per_process=int(ngpus) if float(ngpus).is_integer() else ngpus,
        task_id=name,
        env=env,
        run_dir=_abs(cwd, here) if cwd else here,
        tag=tag,
        executor_name=executor,
    )
    if fn is not None:
        args, kwargs = _call_arguments(words)
        # by reference: the cluster imports it (`_load_callable`)
        task = make_task(fn, args=args, kwargs=kwargs, serialize_executable_by_value=False,
                         **common)  # fmt: skip
    else:
        task = make_task(
            words[0],
            args=tuple(words[1:]),  # kept as given: `run_cmd` splits only the first word
            stdout_file=_abs(stdout, here) if stdout else None,
            stderr_file=_abs(stderr, here) if stderr else None,
            **common,
        )
        _default_output_files(task, here, batch, row)
    return task


def _load_call_or_check_command(call: Optional[str], words: Optional[List[str]],
                                stdout: Optional[str], stderr: Optional[str], usage: str):  # fmt: skip
    """The --call function (None for a command); exits 2 on a missing command or on output
    files given for a function (its result is its return value)."""
    if call is None:
        if not words:
            print(f"No command given: {usage}", file=sys.stderr)
            raise typer.Exit(2)
        return None
    if stdout or stderr:
        print("--stdout / --stderr are for commands; a --call task returns its result",
              file=sys.stderr)  # fmt: skip
        raise typer.Exit(2)
    return _load_callable(call)


def _put_task(mb, call: Optional[str], words: List[str], nnodes: int, ppn: int,
              ngpus: float, env: List[str], cwd: Optional[str], name: Optional[str],
              tag: Optional[str], executor: Optional[str], after: List[str],
              stdout: Optional[str], stderr: Optional[str]) -> str:  # fmt: skip
    """Build the task (a command, or ``--call``'s function), put it (a batch of one), return
    its id (the batch's)."""
    from ensemble_launcher.mailbox import new_batch_id

    fn = _load_call_or_check_command(call, words, stdout, stderr,
                                     "el submit [options] -- CMD ARGS...")  # fmt: skip
    batch = new_batch_id()
    task = _build_task(fn, words or [], nnodes, ppn, ngpus, _parse_env(env), cwd,
                       name or batch, tag, executor, stdout, stderr, os.getcwd(), batch, 0)  # fmt: skip
    return _put(mb, [task], after, batch)


def _put(mb, tasks: list, after: List[str], batch: str) -> str:
    """Put ``tasks`` as batch ``batch``; exit 2 on an unknown --after batch."""
    try:
        return mb.put_tasks(tasks, after=after or (), batch=batch)
    except KeyError as e:
        print(f"Cannot submit: {e.args[0]}", file=sys.stderr)
        raise typer.Exit(2) from None


_CALL_OPT = typer.Option(
    None, "--call",
    help="Run a Python function instead of a command: MODULE:FUNCTION, importable here and "
         "on the cluster; the words after -- are its arguments (NAME=VALUE: keyword; JSON "
         "values)",
)  # fmt: skip


@el.command(context_settings={"allow_interspersed_args": False})
def submit(
    cmd: Optional[List[str]] = typer.Argument(None, help="The command, or --call's arguments"),
    call: Optional[str] = _CALL_OPT,
    nnodes: int = typer.Option(1, help="Nodes"),
    ppn: int = typer.Option(1, help="Processes per node"),
    ngpus: float = typer.Option(0, help="GPUs per process"),
    env: List[str] = typer.Option([], "--env", help="KEY=VALUE, repeatable"),
    cwd: Optional[str] = typer.Option(None, help="Run directory (default: this one)"),
    name: Optional[str] = typer.Option(None, help="Task name (default: the id)"),
    tag: Optional[str] = typer.Option(None, help="Task tag"),
    executor: Optional[str] = typer.Option(None, help="Executor name"),
    after: List[str] = typer.Option(
        [], "--after", help="Run after this id (all its tasks done); repeatable"
    ),
    stdout: Optional[str] = typer.Option(None, help="stdout file (default ./.el/out/ID.0.out)"),
    stderr: Optional[str] = typer.Option(None, help="stderr file (default ./.el/out/ID.0.err)"),
    file: Optional[str] = typer.Option(None, "--file", "-f", help="An ensemble JSON file"),
    mailbox: Optional[str] = _MAILBOX_OPT,
    checkpoint_dir: Optional[str] = _CKPT_OPT,
):
    """Put a command (or, with --call, a Python function call) in the mailbox and print its
    id. A command runs without a shell (use `bash -c '...'` for pipes and redirects). With
    -f FILE: the file's tasks, as one batch (its id printed; same as el submit-batch -f)."""
    with _open_mailbox_client(mailbox, checkpoint_dir) as mb:
        if file:
            from ensemble_launcher.mailbox import new_batch_id

            batch = new_batch_id()
            print(_put(mb, _file_tasks(file, batch), after, batch))
            return
        print(_put_task(mb, call, cmd, nnodes, ppn, ngpus, env, cwd, name, tag, executor,
                        after, stdout, stderr))  # fmt: skip


# Fields `expand_ensemble` / `TaskFactory` give a meaning; a --param can't use these names.
_RESERVED_PARAMS = {"nnodes", "ppn", "relation", "cmd_template", "run_dir", "env", "id", "index",
                    "ensemble_name", "ngpus_per_process", "stdout_file", "stderr_file",
                    "cpu_affinity", "gpu_affinity"}  # fmt: skip


def _param_value(text: str):
    """One --param item: a JSON number / bool / string if it parses as one, else the text."""
    try:
        v = json.loads(text)
    except ValueError:
        return text
    return v if isinstance(v, (int, float, str, bool)) else text


def _parse_params(params: List[str]) -> dict:
    """``--param seed=1,2,3`` -> ``{"seed": [1, 2, 3]}``; ``--param lr=linspace(0,1,5)`` is
    kept as text for `expand_ensemble`."""
    out = {}
    for item in params:
        k, sep, v = item.partition("=")
        k = k.strip()
        if not sep or not k or "{" in k or "}" in k:
            print(f"--param expects NAME=V1,V2,... or NAME=linspace(a,b,n), got {item!r}",
                  file=sys.stderr)  # fmt: skip
            raise typer.Exit(2)
        if k in _RESERVED_PARAMS:
            print(f"--param {k}: reserved name, pick another", file=sys.stderr)
            raise typer.Exit(2)
        if k in out:
            print(f"--param {k} given twice", file=sys.stderr)
            raise typer.Exit(2)
        v = v.strip()
        out[k] = v if v.startswith("linspace") else [_param_value(x.strip()) for x in v.split(",")]
    return out


def _batch_tasks(batch: str, fn, cmd: List[str], params: dict, relation: str, nnodes: int,
                 ppn: int, ngpus: float, env: dict, cwd: Optional[str], name: Optional[str],
                 tag: Optional[str], executor: Optional[str], stdout: Optional[str],
                 stderr: Optional[str]) -> list:  # fmt: skip
    """One Task per row of the ensemble ``params`` x ``relation``: ``{name}`` / ``{index}``
    filled in the command words (or ``fn``'s argument words), --cwd, --name, --stdout and
    --stderr."""
    from ensemble_launcher.ensemble.ensemble import expand_ensemble, fill_template

    info = {"cmd_template": " ".join(cmd), "relation": relation, "nnodes": nnodes, **params}
    try:
        rows, _ = expand_ensemble("batch", info)
    except ValueError as e:
        print(f"Cannot expand the batch: {e}", file=sys.stderr)
        raise typer.Exit(2) from None
    opts = list(params) + ["index"]
    templated = cmd + [t for t in (cwd, name, stdout, stderr) if t]
    for k in params:
        if not any(f"{{{k}}}" in t for t in templated):
            print(f"warning: --param {k} is not used ({{{k}}} appears nowhere)", file=sys.stderr)
    tasks = []
    here = os.getcwd()
    for row in rows:

        def fill(t, row=row):
            return fill_template(t, row, opts) if t else t

        tasks.append(_build_task(
            fn, [fill(w) for w in cmd], nnodes, ppn, ngpus, env, fill(cwd),
            fill(name) if name else f"{batch[:20]}-{row['index']}", tag, executor,
            fill(stdout), fill(stderr), here, batch, len(tasks),
        ))  # fmt: skip
    return tasks


def _file_tasks(file: str, batch: str) -> list:
    """The tasks of an ensemble JSON file (the format of `el start`), as rows of ``batch``."""
    from ensemble_launcher.ensemble import TaskFactory

    try:
        with open(file) as f:
            infos = json.load(f)["ensembles"]
        tasks = [t for n, i in infos.items() for t in TaskFactory.get_tasks(n, i).values()]
    except (OSError, KeyError, ValueError) as e:
        print(f"Cannot read {file}: {e!r}", file=sys.stderr)
        raise typer.Exit(2) from None
    here = os.getcwd()
    for row, t in enumerate(tasks):
        _default_output_files(t, here, batch, row)
    return tasks


@el.command("submit-batch", context_settings={"allow_interspersed_args": False})
def submit_batch(
    cmd: Optional[List[str]] = typer.Argument(
        None, help="The command template, or --call's argument templates"
    ),
    call: Optional[str] = _CALL_OPT,
    param: List[str] = typer.Option(
        [], "--param", "-p", help="NAME=V1,V2,... or NAME=linspace(a,b,n); repeatable"
    ),  # fmt: skip
    relation: str = typer.Option(
        "many-to-many", help="many-to-many: every combination; one-to-one: zipped"
    ),  # fmt: skip
    file: Optional[str] = typer.Option(None, "--file", "-f", help="An ensemble JSON file"),
    nnodes: int = typer.Option(1, help="Nodes per task"),
    ppn: int = typer.Option(1, help="Processes per node"),
    ngpus: float = typer.Option(0, help="GPUs per process"),
    env: List[str] = typer.Option([], "--env", help="KEY=VALUE, repeatable"),
    cwd: Optional[str] = typer.Option(None, help="Run directory, may use {NAME} (default: here)"),
    name: Optional[str] = typer.Option(None, help="Task name template, e.g. 'sim-{seed}'"),
    tag: Optional[str] = typer.Option(None, help="Task tag"),
    executor: Optional[str] = typer.Option(None, help="Executor name"),
    after: List[str] = typer.Option(
        [], "--after", help="Every task runs after this id (all its tasks done); repeatable"
    ),
    stdout: Optional[str] = typer.Option(
        None, help="stdout file template (default ./.el/out/ID.out)"
    ),
    stderr: Optional[str] = typer.Option(
        None, help="stderr file template (default ./.el/out/ID.err)"
    ),
    mailbox: Optional[str] = _MAILBOX_OPT,
    checkpoint_dir: Optional[str] = _CKPT_OPT,
):
    """Put an ensemble of commands (or of --call function calls) in the mailbox as one batch
    and print the batch id.

    Each --param gives a list of values; `{NAME}` (and `{index}`) in the command words,
    --cwd, --name, --stdout and --stderr is replaced per task. --relation many-to-many makes
    one task per combination, one-to-one zips the lists. Or -f FILE: the ensemble JSON file
    format of `el start`. Then: el status / wait / result / cancel ID (--row R for one
    task)."""
    from ensemble_launcher.mailbox import new_batch_id

    batch = new_batch_id()
    if file:
        if cmd or param or call:
            print("-f FILE can't be combined with a command, --call or --param", file=sys.stderr)
            raise typer.Exit(2)
        tasks = _file_tasks(file, batch)
    else:
        fn = _load_call_or_check_command(call, cmd, stdout, stderr,
                                         "el submit-batch [options] -- CMD ARGS...")  # fmt: skip
        cmd = cmd or []
        if relation not in ("many-to-many", "one-to-one"):
            print(f"--relation: many-to-many or one-to-one, not {relation!r}", file=sys.stderr)
            raise typer.Exit(2)
        tasks = _batch_tasks(batch, fn, cmd, _parse_params(param), relation, nnodes, ppn, ngpus,
                             _parse_env(env), cwd, name, tag, executor, stdout, stderr)  # fmt: skip
    if not tasks:
        print("The batch has no tasks", file=sys.stderr)
        raise typer.Exit(2)
    with _open_mailbox_client(mailbox, checkpoint_dir) as mb:
        _put(mb, tasks, after, batch)
    print(batch)
    print(f"{len(tasks)} tasks", file=sys.stderr)


def _print_file(path: Optional[str], stream) -> None:
    if path and os.path.exists(path):
        with open(path, errors="replace") as f:
            data = f.read()
        if data:
            stream.write(data)
            stream.flush()


def _is_command(mb, batch: str, row: int) -> Tuple[Optional[str], Optional[str], bool]:
    """``(stdout file, stderr file, whether it is a command)`` of a task."""
    try:
        task = mb.task(batch, row)
        return task.stdout_file, task.stderr_file, isinstance(task.executable, str)
    except Exception:
        return None, None, False


def _print_outputs(mb, res, label: bool) -> bool:
    """Print each row's output: a command's stdout / stderr files, a function's return
    value, or why it failed (on stderr). ``label``: a ``== row R ==`` line before each.
    Whether every row is done."""
    from ensemble_launcher.mailbox import TaskState

    all_done = True
    for i in range(len(res)):
        row, state = int(res.rows[i]), res.state(i)
        if label:
            print(f"== row {row}: {state.value} ==", flush=True)
        r = res.result(i)
        if r is None:  # not finished
            all_done = False
            if not label:
                print(f"{res.batch}: {state.value}", file=sys.stderr)
            continue
        out, err, is_cmd = _is_command(mb, res.batch, row)
        if is_cmd:
            _print_file(out, sys.stdout)
            _print_file(err, sys.stderr)
        elif r.success:
            print(repr(r.data), flush=True)
        if state != TaskState.DONE:
            all_done = False
            print(f"{res.batch} row {row}: {state.value}: {r.exception or ''}", file=sys.stderr)
    return all_done


@el.command(context_settings={"allow_interspersed_args": False})
def run(
    cmd: Optional[List[str]] = typer.Argument(None, help="The command, or --call's arguments"),
    call: Optional[str] = _CALL_OPT,
    nnodes: int = typer.Option(1, help="Nodes"),
    ppn: int = typer.Option(1, help="Processes per node"),
    ngpus: float = typer.Option(0, help="GPUs per process"),
    env: List[str] = typer.Option([], "--env", help="KEY=VALUE, repeatable"),
    cwd: Optional[str] = typer.Option(None, help="Run directory (default: this one)"),
    name: Optional[str] = typer.Option(None, help="Task name (default: the id)"),
    tag: Optional[str] = typer.Option(None, help="Task tag"),
    executor: Optional[str] = typer.Option(None, help="Executor name"),
    after: List[str] = typer.Option(
        [], "--after", help="Run after this id (all its tasks done); repeatable"
    ),
    stdout: Optional[str] = typer.Option(None, help="stdout file (default ./.el/out/ID.0.out)"),
    stderr: Optional[str] = typer.Option(None, help="stderr file (default ./.el/out/ID.0.err)"),
    timeout: Optional[float] = typer.Option(None, help="Seconds to wait (default: forever)"),
    mailbox: Optional[str] = _MAILBOX_OPT,
    checkpoint_dir: Optional[str] = _CKPT_OPT,
):
    """Put a command (or a --call function call) in the mailbox, wait for it, and print its
    output (a function: its return value). Exit code: 0 done, 1 failed / lost / cancelled,
    124 timed out. Ctrl-C stops waiting; the task keeps going."""
    with _open_mailbox_client(mailbox, checkpoint_dir) as mb:
        batch = _put_task(mb, call, cmd, nnodes, ppn, ngpus, env, cwd, name, tag, executor,
                          after, stdout, stderr)  # fmt: skip
        try:
            info = mb.wait(batch, timeout=timeout)
        except KeyboardInterrupt:
            print(f"\nStopped waiting; {batch} keeps running.", file=sys.stderr)
            raise typer.Exit(130) from None
        if info is None or not info.finished:
            print(f"{batch}: {info.summary() if info else 'unknown'} after {timeout}s",
                  file=sys.stderr)  # fmt: skip
            raise typer.Exit(124)
        if not _print_outputs(mb, mb.results(batch, [0]), label=False):
            raise typer.Exit(1)


_ROW_OPT = typer.Option(None, "--row", "-r", help="Only this row (task) of the batch; repeatable")


def _status_or_exit(mb, batch: str):
    info = mb.status(batch)
    if info is None:
        print(f"{batch}: unknown", file=sys.stderr)
        raise typer.Exit(1)
    return info


def _task_table(mb, batch: str, rows: Optional[List[int]]) -> List[dict]:
    """A table row per task: its row, name, state, attempts and shape."""
    from ensemble_launcher.mailbox import CODE_STATE

    rs, codes, tries = mb.row_states(batch, rows)
    infos = mb.task_info(batch, rs)
    return [{"row": int(r), "name": i.get("task_id"), "state": CODE_STATE[int(c)].value,
             "attempts": int(t), "nnodes": i.get("nnodes"), "ppn": i.get("ppn")}
            for r, c, t, i in zip(rs, codes, tries, infos)]  # fmt: skip


def _print_task_table(rows: List[dict]) -> None:
    print(f"{'ROW':>7} {'NAME':<34} {'STATE':<10} {'TRIES':>5} {'SHAPE':>8}")
    for r in rows:
        shape = f"{r['nnodes']}x{r['ppn']}"
        print(f"{r['row']:>7} {str(r['name']):<34} {r['state']:<10} {r['attempts']:>5} "
              f"{shape:>8}")  # fmt: skip


def _batch_json(info) -> dict:
    return {"id": info.id, "n": info.n, "finished": info.finished,
            "counts": {s.value: c for s, c in info.counts.items() if c},
            "submitted_at": info.submitted_at, "finished_at": info.finished_at,
            "after": info.after, "error": info.error}  # fmt: skip


@el.command()
def status(
    id: str = typer.Argument(..., help="The id el submit / submit-batch printed"),
    row: Optional[List[int]] = _ROW_OPT,
    tasks: bool = typer.Option(False, "--tasks", help="One line per task too"),
    as_json: bool = typer.Option(False, "--json", help="JSON output"),
    mailbox: Optional[str] = _MAILBOX_OPT,
    checkpoint_dir: Optional[str] = _CKPT_OPT,
):
    """Show how many of the id's tasks are in each state, and with --tasks (or --row) each
    task's. Exit code 1 if the id is unknown."""
    with _open_mailbox_client(mailbox, checkpoint_dir) as mb:
        info = _status_or_exit(mb, id)
        table = _task_table(mb, id, row) if (tasks or row) else None
    if as_json:
        out = _batch_json(info)
        if table is not None:
            out["tasks"] = table
        print(json.dumps(out, indent=2))
        return
    print(info.summary())
    if info.error:
        print(f"error: {info.error}")
    if table is not None:
        _print_task_table(table)


@el.command()
def wait(
    id: str = typer.Argument(..., help="The id el submit / submit-batch printed"),
    row: Optional[List[int]] = _ROW_OPT,
    timeout: Optional[float] = typer.Option(None, help="Seconds to wait (default: forever)"),
    mailbox: Optional[str] = _MAILBOX_OPT,
    checkpoint_dir: Optional[str] = _CKPT_OPT,
):
    """Wait for the id's tasks (or only --row ones) to finish. Exit code: 0 all done, 1 any
    not done (or the id is unknown), 124 timed out."""
    from ensemble_launcher.mailbox import CODE_STATE, STATE_CODE, TERMINAL, TaskState

    with _open_mailbox_client(mailbox, checkpoint_dir) as mb:
        _status_or_exit(mb, id)
        try:
            if not row:
                info = mb.wait(id, timeout=timeout)
                if info is None:  # expired while we waited
                    print(f"{id}: unknown", file=sys.stderr)
                    raise typer.Exit(1)
                print(info.summary())
                if not info.finished:
                    raise typer.Exit(124)
                if info.counts.get(TaskState.DONE, 0) != info.n:
                    raise typer.Exit(1)
                return
            # Some rows only: the doorbell rings for the whole batch, so poll their states.
            deadline = None if timeout is None else time.monotonic() + timeout
            terminal = [STATE_CODE[s] for s in TERMINAL]
            delay = 0.05
            while True:
                got = mb.row_states(id, row)
                if got is None:
                    print(f"{id}: unknown", file=sys.stderr)
                    raise typer.Exit(1)
                rs, codes, _ = got
                if all(int(c) in terminal for c in codes):
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    break
                time.sleep(delay if deadline is None else min(delay, deadline - time.monotonic()))
                delay = min(delay * 2, 0.5)
        except KeyboardInterrupt:
            print("\nStopped waiting; the tasks keep running.", file=sys.stderr)
            raise typer.Exit(130) from None
    for r, c in zip(rs, codes):
        print(f"row {int(r)} {CODE_STATE[int(c)].value}")
    if len(rs) != len(row):
        print("some rows are out of range", file=sys.stderr)
        raise typer.Exit(1)
    if not all(int(c) in terminal for c in codes):
        raise typer.Exit(124)
    if any(int(c) != STATE_CODE[TaskState.DONE] for c in codes):
        raise typer.Exit(1)


@el.command()
def result(
    id: str = typer.Argument(..., help="The id el submit / submit-batch printed"),
    row: Optional[List[int]] = _ROW_OPT,
    mailbox: Optional[str] = _MAILBOX_OPT,
    checkpoint_dir: Optional[str] = _CKPT_OPT,
):
    """Print the output of the id's tasks (or only --row ones): a command's stdout file, a
    function's return value, or its error. With more than one task, each is headed by
    ``== row R: STATE ==``. Exit code 0 only if every one is done."""
    with _open_mailbox_client(mailbox, checkpoint_dir) as mb:
        res = mb.results(id, row)
        if res is None:
            print(f"{id}: unknown", file=sys.stderr)
            raise typer.Exit(1)
        if row and len(res) != len(row):
            print("some rows are out of range", file=sys.stderr)
            raise typer.Exit(1)
        if not _print_outputs(mb, res, label=len(res) > 1):
            raise typer.Exit(1)


@el.command(name="ls")
def ls(
    limit: int = typer.Option(50, help="Most ids to show"),
    mailbox: Optional[str] = _MAILBOX_OPT,
    checkpoint_dir: Optional[str] = _CKPT_OPT,
):
    """List recent ids (each a batch of tasks), newest first."""
    with _open_mailbox_client(mailbox, checkpoint_dir) as mb:
        infos = mb.list(limit=limit)
    now = time.time()
    print(f"{'ID':<32} {'TASKS':>8} {'AGE':>9}  STATES")
    for i in infos:
        age = f"{now - i.submitted_at:.1f}s" if i.submitted_at else "-"
        print(f"{i.id:<32} {i.n:>8} {age:>9}  {i.summary().partition(': ')[2]}")


@el.command()
def cancel(
    id: str = typer.Argument(..., help="The id el submit / submit-batch printed"),
    row: Optional[List[int]] = _ROW_OPT,
    mailbox: Optional[str] = _MAILBOX_OPT,
    checkpoint_dir: Optional[str] = _CKPT_OPT,
):
    """Cancel the id's tasks (or only --row ones) that have not started; the rest keep
    going. Exit code 1 if the id is unknown, or --row was given and any of them had
    started."""
    with _open_mailbox_client(mailbox, checkpoint_dir) as mb:
        n = _status_or_exit(mb, id).n
        k = mb.cancel(id, row)
    if k is None:
        print(f"{id}: unknown", file=sys.stderr)
        raise typer.Exit(1)
    print(f"cancelled {k} of {len(set(row)) if row else n}")
    if row and k != len(set(row)):
        raise typer.Exit(1)


@el.command()
def bridge(
    checkpoint_dir: str = typer.Option(
        ..., "--checkpoint-dir", envvar="EL_CHECKPOINT_DIR", help="The cluster's checkpoint dir"
    ),  # fmt: skip
    mailbox: Optional[str] = _MAILBOX_OPT,
    node: str = typer.Option("global", help="Node to submit to"),
    consumer: Optional[str] = typer.Option(None, help="Bridge name (default host-pid)"),
    max_attempts: int = typer.Option(3, help="Sends per task before it is lost"),
    heartbeat: float = typer.Option(10.0, help="Liveness beat, seconds"),
    dead_after: float = typer.Option(30.0, help="Seconds of silence before a bridge is dead"),
    checkpoint_timeout: float = typer.Option(600.0, help="Seconds to wait for the cluster"),
):
    """Run a mailbox bridge in the foreground: take batches of tasks from the mailbox, send
    them to the cluster, write the results back. SIGTERM / Ctrl-C stop it; unfinished tasks
    are requeued."""
    import logging

    from ensemble_launcher.mailbox import MailboxBridge

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    b = MailboxBridge(
        _open_mailbox_client(mailbox, checkpoint_dir), checkpoint_dir, node_id=node,
        consumer=consumer, max_attempts=max_attempts, heartbeat_s=heartbeat,
        dead_after_s=dead_after, checkpoint_timeout=checkpoint_timeout,
    )  # fmt: skip
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: b.stop())
    b.run()
    b.mailbox_client.close()


if __name__ == "__main__":
    el()


# ----------------------------------------------------------------------------- #
#  el mailbox start / stop / status: the mailbox's server, outliving clusters    #
# ----------------------------------------------------------------------------- #

mailbox_app = typer.Typer(
    help="Run the mailbox's server (e.g. redis-server); it outlives clusters."
)
el.add_typer(mailbox_app, name="mailbox")

_DIR_OPT = typer.Option(
    os.path.join(_EL_DIR, "mailbox"), "--dir", help="Data dir (tasks, port, password)."
)


def _point_cli_at(backend: str, url: str) -> None:
    os.makedirs(_EL_DIR, exist_ok=True)
    pointer = {"backend": backend, "url": url}
    path = os.path.join(_EL_DIR, _MAILBOX_JSON)
    if os.path.exists(path):
        with open(path) as f:
            pointer = {**json.load(f), **pointer}
    _write_private(path, pointer)


@mailbox_app.command("start")
def mailbox_start(
    data_dir: str = _DIR_OPT,
    backend: Optional[str] = typer.Option(
        None, help="Mailbox backend; default the one in --dir, else redis."
    ),
    port: Optional[int] = typer.Option(None, help="Port; default the last one, else a free one."),
    bind: str = typer.Option("0.0.0.0", help="Address to listen on (127.0.0.1: this host only)."),
    host: Optional[str] = typer.Option(None, help="Host name in the URL; default this host."),
    binary: Optional[str] = typer.Option(None, help="Server binary; default from PATH."),
):
    """Start the mailbox's server (or report the running one) and point ./.el at it. Tasks
    can be submitted before any cluster runs; `el start` picks them up."""
    from ensemble_launcher.mailbox import create_mailbox_server

    try:
        server = create_mailbox_server(backend, data_dir)
        was_up = server.status() is not None
        info = server.start(port=port, bind=bind, host=host, binary=binary)
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"Cannot start the mailbox: {e}", file=sys.stderr)
        raise typer.Exit(1) from None
    _point_cli_at(info.backend, info.url)
    print(f"Mailbox ({info.backend}) {'already running' if was_up else 'started'}: "
          f"PID {info.pid}, {info.address}, data in {info.dir}")  # fmt: skip
    print("URL (holds the password) in ./.el/mailbox.json; elsewhere: "
          "export EL_MAILBOX=$(el mailbox url)")  # fmt: skip


def _running(data_dir: str):
    from ensemble_launcher.mailbox import create_mailbox_server

    try:
        return create_mailbox_server(None, data_dir).status()
    except ValueError:
        return None


@mailbox_app.command("stop")
def mailbox_stop(data_dir: str = _DIR_OPT):
    """Stop the mailbox's server. Queued tasks are kept on disk for the next start."""
    from ensemble_launcher.mailbox import create_mailbox_server

    if not create_mailbox_server(None, data_dir).stop():
        print("No mailbox server running.")
        raise typer.Exit(1)
    print("Mailbox stopped (data kept).")


@mailbox_app.command("status")
def mailbox_status(data_dir: str = _DIR_OPT):
    """Is the mailbox's server up; how many tasks it holds per state."""
    info = _running(data_dir)
    if info is None:
        print("Mailbox server not running.")
        raise typer.Exit(1)
    print(f"running ({info.backend}): PID {info.pid}, {info.address}, data in {info.dir}")
    with _open_mailbox_client(info.url, None) as mb:
        counts = {}
        for batch in mb.list(limit=1_000_000):
            for state, c in batch.counts.items():
                if c:
                    counts[state.value] = counts.get(state.value, 0) + c
    print("tasks: " + (", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "none"))


@mailbox_app.command("url")
def mailbox_url(data_dir: str = _DIR_OPT):
    """Print the running mailbox's URL (it holds the password)."""
    info = _running(data_dir)
    if info is None:
        print("Mailbox server not running.", file=sys.stderr)
        raise typer.Exit(1)
    print(info.url)
