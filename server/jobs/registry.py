"""The job registries: running and finished analyses and builds, the per-bank
build slots, and the executors the jobs run on."""
import time
from concurrent.futures import ThreadPoolExecutor

from quart import jsonify

from server import config

DELETING = "sletting"  # active_builds marker while a bank is being deleted


class JobRegistry:
    def __init__(self):
        # Analyses (POST /aggregate/stream). job_id -> {"status":
        # "running"|"done"|"error"|"cancelled", "events": [...], "result": {...},
        # "cancel_event": Event, "done_at": <monotonic seconds when it reached
        # a terminal status>}
        self.analyses: dict = {}
        # Builds: reindex and materialize jobs. job_id -> {"status", "events",
        # "index_name", "mode"}.
        self.builds: dict = {}
        # bank name → id of the build job holding it (or DELETING). Only touched
        # on the event loop (the job thread releases it through
        # call_soon_threadsafe), so a check and a claim can't interleave.
        self.active_builds: dict = {}
        # Each analysis fans out to its own extraction pool, so analyses run on
        # a dedicated executor and can't starve the shared default executor
        # that /query, /skill/query and the file endpoints use. Builds too.
        self.analysis_executor = ThreadPoolExecutor(max_workers=config.MAX_CONCURRENT_ANALYSES,
                                                    thread_name_prefix="analysis")
        self.build_executor = ThreadPoolExecutor(max_workers=config.MAX_CONCURRENT_BUILDS,
                                                 thread_name_prefix="build")

    def shutdown(self) -> None:
        self.analysis_executor.shutdown(wait=False, cancel_futures=True)
        self.build_executor.shutdown(wait=False, cancel_futures=True)

    # ── Analyses ──

    def purge_old_analyses(self) -> None:
        """Remove finished jobs whose results have outlived JOB_TTL_SECONDS. Running
        jobs (no done_at yet) are always kept. Call when a new job is created."""
        now = time.monotonic()
        for jid, job in list(self.analyses.items()):
            done_at = job.get("done_at")
            if done_at is not None and now - done_at > config.JOB_TTL_SECONDS:
                self.analyses.pop(jid, None)

    def running_analyses(self) -> int:
        return sum(1 for j in self.analyses.values() if j.get("status") == "running")

    # ── Builds ──

    def build_running(self, name: str, message: str):
        """409 for a bank whose build slot is taken. `job_kind` says what holds
        it: "build" (reindex), "materialize" or "delete" (job_id null)."""
        holder = self.active_builds.get(name)
        if holder == DELETING:
            kind, job_id = "delete", None
        else:
            job_id = holder
            mode = (self.builds.get(holder) or {}).get("mode")
            kind = "materialize" if mode == "materialize" else "build"
        return jsonify({"error": message, "code": "build_running",
                        "job_id": job_id, "job_kind": kind}), 409
