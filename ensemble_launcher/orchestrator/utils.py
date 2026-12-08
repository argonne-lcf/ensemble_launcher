# Bootstrap of one mpiexec of children, one rank per child. The file maps each head host to
# the dicts of its children, in rank order; a rank takes its own by host and local rank. A file
# with one host (e.g. one child) needs no hostname match.
async_load_str_file = "import json, os, socket; from ensemble_launcher.loop import run; "\
           "from datetime import datetime; "\
           "from ensemble_launcher.orchestrator.async_worker import AsyncWorker; "\
           "from ensemble_launcher.orchestrator.async_master import AsyncMaster; "\
           "from ensemble_launcher.orchestrator.async_workstealing_worker import AsyncWorkStealingWorker; "\
           "from ensemble_launcher.orchestrator.async_workstealing_master import AsyncWorkStealingMaster; "\
           "start = datetime.now(); "\
           "hosts = json.load(open(json_file_path)); "\
           "mine = hosts[socket.gethostname()] if len(hosts) > 1 else next(iter(hosts.values())); "\
           "rank = os.environ.get('MPI_LOCALRANKID', os.environ.get('PALS_LOCAL_RANKID')); "\
           "child_dict = mine[0 if rank is None else int(rank)]; "\
           "after_deserialization = datetime.now(); "\
           "class_map = {'AsyncWorker': AsyncWorker, 'AsyncMaster': AsyncMaster, 'AsyncWorkStealingWorker': AsyncWorkStealingWorker, 'AsyncWorkStealingMaster': AsyncWorkStealingMaster}; "\
           "child_obj = class_map[child_dict['type']].fromdict(child_dict); "\
           "run(child_obj.run()); "\
           "print(child_obj.node_id, start, after_deserialization);"

def as_task_update(tasks):
    """Initial tasks for a node as one TaskUpdate.

    Accepts a TaskUpdate (returned as is), a dict or iterable of Tasks (encoded once), or
    None / empty (None).
    """
    from ensemble_launcher.comm.messages import TaskUpdate

    if tasks is None or isinstance(tasks, TaskUpdate):
        return tasks
    if isinstance(tasks, dict):
        tasks = list(tasks.values())
    tasks = list(tasks)
    if not tasks:
        return None
    return TaskUpdate.from_tasks(tasks)
