"""Git operations for DeepPeak Forge: branch management, commit+push, clean revert, promote to main."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

from .config import GitConfig


class GitError(RuntimeError):
    pass


@dataclass
class GitOps:
    repo_root: Path
    cfg: GitConfig

    def _run(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(self.repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        if check and proc.returncode != 0:
            raise GitError(
                f"git {' '.join(args)} failed (exit {proc.returncode}): "
                f"{(proc.stderr or proc.stdout).strip()}"
            )
        return proc

    def current_branch(self) -> str:
        return self._run("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()

    def head_sha(self) -> str:
        return self._run("rev-parse", "HEAD").stdout.strip()

    def short_sha(self, ref: str = "HEAD") -> str:
        return self._run("rev-parse", "--short", ref).stdout.strip()

    def dirty_status(self) -> str:
        return self._run("status", "--porcelain").stdout.strip()

    def is_clean(self) -> bool:
        return self.dirty_status() == ""

    def changed_files(self) -> list[str]:
        out = self._run("diff", "--name-only").stdout.splitlines()
        untracked = self._run("ls-files", "--others", "--exclude-standard").stdout.splitlines()
        files = [f.strip() for f in out + untracked if f.strip()]
        return sorted(set(files))

    def working_diff(self) -> str:
        return self._run("diff", "--no-color").stdout

    def show_commit_diff(self, sha: str) -> str:
        return self._run("show", "--no-color", "--format=medium", sha).stdout

    def has_remote(self) -> bool:
        if not self.cfg.remote:
            return False
        proc = self._run("remote", "get-url", self.cfg.remote, check=False)
        return proc.returncode == 0

    def ensure_work_branch(self) -> str:
        """Ensure we are on work_branch (default forge/auto), clean, created from main if absent."""
        dirty = self.dirty_status()
        if dirty:
            raise GitError(
                "Repository working tree is dirty. Commit or stash your local changes before starting Forge.\n"
                f"{dirty}"
            )

        work = self.cfg.work_branch
        main = self.cfg.main_branch

        # Check if work branch already exists locally
        exists_local = self._run("show-ref", "--verify", f"refs/heads/{work}", check=False).returncode == 0
        if exists_local:
            if self.current_branch() != work:
                self._run("checkout", work)
            # If main moved ahead (e.g. after git pull), fast-forward work_branch cleanly when possible
            has_main = self._run("show-ref", "--verify", f"refs/heads/{main}", check=False).returncode == 0
            if has_main and self._run("merge-base", "--is-ancestor", work, main, check=False).returncode == 0:
                self._run("merge", "--ff-only", main, check=False)
        else:
            # Check if work branch exists on remote
            exists_remote = False
            if self.has_remote():
                self._run("fetch", self.cfg.remote, check=False)
                exists_remote = (
                    self._run(
                        "show-ref", "--verify", f"refs/remotes/{self.cfg.remote}/{work}", check=False
                    ).returncode
                    == 0
                )
            if exists_remote:
                self._run("checkout", "-b", work, f"{self.cfg.remote}/{work}")
            else:
                # Branch from main_branch if it exists, else current HEAD
                has_main = self._run("show-ref", "--verify", f"refs/heads/{main}", check=False).returncode == 0
                if has_main:
                    self._run("checkout", "-b", work, main)
                else:
                    self._run("checkout", "-b", work)

        return self.head_sha()

    def restore_working_tree(self) -> None:
        """Discard uncommitted edits on tracked files."""
        self._run("checkout", "--", ".")
        # Clean any stray untracked files inside engine/ only (never touch .deeppeak/)
        self._run("clean", "-fd", "--", "engine/", check=False)

    def commit_and_push_candidate(self, files: list[str], message: str) -> str:
        """Stage specified files, commit on work_branch, and push to remote if configured."""
        if self.current_branch() != self.cfg.work_branch:
            raise GitError(f"Expected branch {self.cfg.work_branch}, got {self.current_branch()}")
        if not files:
            raise GitError("No files to commit")
        self._run("add", "--", *files)
        self._run("commit", "-m", message)
        sha = self.head_sha()
        if self.cfg.push_attempts and self.has_remote():
            self._run("push", "-u", self.cfg.remote, self.cfg.work_branch)
        return sha

    def commit_file_on_work_branch(self, rel_path: str, message: str, push: bool = True) -> str:
        """Commit an auxiliary artifact (like docs/RESULTS.md) on work_branch."""
        self._run("add", "--", rel_path)
        diff_cached = self._run("diff", "--cached", "--name-only").stdout.strip()
        if not diff_cached:
            return self.head_sha()
        self._run("commit", "-m", message)
        sha = self.head_sha()
        if push and self.cfg.push_attempts and self.has_remote():
            self._run("push", "-u", self.cfg.remote, self.cfg.work_branch)
        return sha

    def revert_and_push(self, bad_sha: str, last_good_sha: str, reason: str) -> str:
        """Cleanly revert bad_sha on work_branch (falling back to restoring last_good_sha's tree) and push."""
        if self.current_branch() != self.cfg.work_branch:
            self._run("checkout", self.cfg.work_branch)
        self.restore_working_tree()

        short_bad = self.short_sha(bad_sha)
        msg = f"Revert forge candidate {short_bad}: {reason[:120]}"

        # Try standard git revert first
        rev = self._run("revert", "--no-commit", bad_sha, check=False)
        if rev.returncode != 0:
            # Abort partial revert and cleanly restore exact tree of last_good_sha
            self._run("revert", "--abort", check=False)
            self._run("read-tree", "--reset", "-u", last_good_sha)

        diff_cached = self._run("diff", "--cached", "--name-only").stdout.strip()
        if not diff_cached:
            # Tree already matches last_good_sha
            return self.head_sha()

        self._run("commit", "-m", msg)
        revert_sha = self.head_sha()
        if self.cfg.push_reverts and self.has_remote():
            self._run("push", "-u", self.cfg.remote, self.cfg.work_branch)
        return revert_sha

    def promote_to_main(self, win_sha: str, summary: str) -> str:
        """Promote the verified winning state on work_branch onto main_branch and push."""
        if not self.cfg.promote_to_main:
            return win_sha
        work = self.cfg.work_branch
        main = self.cfg.main_branch

        # Ensure main exists locally
        has_main = self._run("show-ref", "--verify", f"refs/heads/{main}", check=False).returncode == 0
        if not has_main:
            self._run("branch", main, win_sha)
            promoted = win_sha
        else:
            self._run("checkout", main)
            try:
                # Prefer fast-forward if clean; otherwise merge --no-ff with -X theirs to advance cleanly
                ff = self._run("merge", "--ff-only", win_sha, check=False)
                if ff.returncode != 0:
                    merge = self._run(
                        "merge",
                        "--no-ff",
                        "-X",
                        "theirs",
                        "-m",
                        f"Promote DeepPeak Forge win ({self.short_sha(win_sha)}): {summary[:100]}",
                        win_sha,
                        check=False,
                    )
                    if merge.returncode != 0:
                        self._run("merge", "--abort", check=False)
                        raise GitError(f"Failed to merge {win_sha} into {main}: {merge.stderr.strip()}")
                promoted = self.head_sha()
                if self.has_remote():
                    self._run("push", self.cfg.remote, main)
            finally:
                self._run("checkout", work)
                # Keep work_branch aligned with main if a merge commit was created on main
                if self._run("merge-base", "--is-ancestor", work, main, check=False).returncode == 0:
                    self._run("merge", "--ff-only", main, check=False)
                    if self.cfg.push_attempts and self.has_remote():
                        self._run("push", "-u", self.cfg.remote, work, check=False)
        return promoted
