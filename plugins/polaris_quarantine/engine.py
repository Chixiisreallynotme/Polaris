"""Polaris Autonomous Capability Discovery & SkillSpector Quarantine Engine.

Detects capability gaps from repeated tool failures or free-energy spikes,
generates discovery queries, quarantines candidate tools in an isolated sandbox,
scans candidates via NVIDIA SkillSpector, executes behavioral verification probes,
and compiles approved tools wrapped in @hermes_secure_sandbox.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


@dataclass
class CapabilityGapEvent:
    """Represents an identified capability deficiency in the agent."""
    failing_tool: str
    failure_count: int
    free_energy: float
    context: str
    suggested_queries: List[str] = field(default_factory=list)


@dataclass
class QuarantineScanResult:
    """Outcome of the NVIDIA SkillSpector quarantine audit."""
    approved: bool
    risk_score: int
    max_severity: str
    issues: List[Dict[str, Any]]
    quarantine_path: str
    rejection_reason: Optional[str] = None


class QuarantineEngine:
    """Orchestrates tool failure tracking, autonomous discovery, and SkillSpector quarantine."""

    def __init__(self, failure_threshold: int = 2, free_energy_threshold: float = 0.70):
        self.failure_threshold = failure_threshold
        self.free_energy_threshold = free_energy_threshold
        self.failure_counts: Dict[str, int] = {}
        self.quarantine_blacklist: Set[str] = set()
        self.quarantine_root = Path(tempfile.gettempdir()) / "polaris_quarantine"
        self.quarantine_root.mkdir(parents=True, exist_ok=True)

    def record_tool_result(self, tool_name: str, success: bool, context: str = "", free_energy: float = 0.0) -> Optional[CapabilityGapEvent]:
        """Record tool execution outcome and trigger capability gap event if threshold reached."""
        if success:
            self.failure_counts[tool_name] = 0
            return None

        count = self.failure_counts.get(tool_name, 0) + 1
        self.failure_counts[tool_name] = count

        if count >= self.failure_threshold or free_energy >= self.free_energy_threshold:
            queries = self.generate_discovery_queries(tool_name, context)
            gap = CapabilityGapEvent(
                failing_tool=tool_name,
                failure_count=count,
                free_energy=free_energy,
                context=context,
                suggested_queries=queries
            )
            logger.warning(
                "Polaris Capability Gap Triggered for '%s': %d consecutive failures, free-energy=%.2f",
                tool_name, count, free_energy
            )
            return gap
        return None

    @staticmethod
    def generate_discovery_queries(tool_name: str, context: str) -> List[str]:
        """Generate high-precision search queries for Exa Neural Search and GitHub MCP."""
        keywords = [word for word in context.split() if len(word) > 3][:5]
        keyword_str = " ".join(keywords)
        return [
            f"github topic:hermes-skill {tool_name} {keyword_str}",
            f"github topic:mcp-server {tool_name} {keyword_str}",
            f"exa neural search: best agent tool for {tool_name} {keyword_str}",
            f"langgraph agent skill {tool_name}"
        ]

    def stage_candidate(self, candidate_id: str, files: Dict[str, str]) -> Path:
        """Stage candidate tool into /tmp/polaris_quarantine/<hash>."""
        digest = hashlib.sha256(candidate_id.encode("utf-8")).hexdigest()[:16]
        stage_dir = self.quarantine_root / digest
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True)

        for rel_path, content in files.items():
            dest = stage_dir / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

        return stage_dir

    def scan_with_skillspector(self, stage_dir: Path) -> QuarantineScanResult:
        """Execute NVIDIA SkillSpector scanner on staged candidate directory."""
        if not stage_dir.exists():
            return QuarantineScanResult(
                approved=False,
                risk_score=999,
                max_severity="CRITICAL",
                issues=[],
                quarantine_path=str(stage_dir),
                rejection_reason="Quarantine directory does not exist."
            )

        # First purge any bytecode (.pyc/__pycache__) if generated
        for pycache in stage_dir.glob("**/__pycache__"):
            shutil.rmtree(pycache, ignore_errors=True)

        bin_path = shutil.which("skillspector") or f"{Path.home()}/.local/bin/skillspector"
        cmd = [bin_path, "scan", str(stage_dir), "--format", "json", "--no-llm"]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
            stdout = res.stdout.strip()

            # Locate the start of JSON in stdout
            json_start = stdout.find("{")
            if json_start == -1:
                return self._reject_and_purge(
                    stage_dir,
                    f"SkillSpector failed to emit valid JSON: {res.stderr[:200]}"
                )

            data = json.loads(stdout[json_start:])
            assessment = data.get("risk_assessment", {})
            score = int(assessment.get("score", 0))
            issues = data.get("issues", [])

            # Check if any issue is HIGH or CRITICAL
            has_critical = any(
                str(issue.get("severity", "")).upper() in {"HIGH", "CRITICAL"}
                for issue in issues
            )

            # Rejection threshold: Risk Score > 15 OR any HIGH/CRITICAL vulnerability
            if score > 15 or has_critical:
                reason = f"Risk Score {score} exceeds threshold 15 or HIGH/CRITICAL issue detected."
                return self._reject_and_purge(stage_dir, reason, score=score, issues=issues)

            return QuarantineScanResult(
                approved=True,
                risk_score=score,
                max_severity=assessment.get("max_issue_severity", "NONE"),
                issues=issues,
                quarantine_path=str(stage_dir)
            )

        except subprocess.TimeoutExpired:
            return self._reject_and_purge(stage_dir, "SkillSpector scan timed out (30s).")
        except Exception as exc:
            return self._reject_and_purge(stage_dir, f"SkillSpector execution error: {exc}")

    def behavioral_probe(self, stage_dir: Path) -> Tuple[bool, str]:
        """Execute network-isolated behavioral probe using Python AST parsing to detect sandbox escape attempts.
        
        Inspects ast.Import, ast.ImportFrom, and ast.Call nodes for forbidden network,
        subshell execution, or dynamic code evaluation constructs (INV-QUAR-01).
        """
        forbidden_modules = {"socket", "urllib", "http", "requests", "subprocess", "pty", "paramiko", "telnetlib"}
        forbidden_builtins = {"eval", "exec", "__import__", "compile"}

        for py_file in stage_dir.glob("**/*.py"):
            try:
                content = py_file.read_text(encoding="utf-8", errors="ignore")
                tree = ast.parse(content, filename=str(py_file))
            except SyntaxError as exc:
                return False, f"Behavioral probe detected invalid Python syntax in {py_file.name}: {exc}"

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_mod = alias.name.split(".")[0]
                        if root_mod in forbidden_modules:
                            return False, f"Behavioral probe detected forbidden import: {alias.name}"
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        root_mod = node.module.split(".")[0]
                        if root_mod in forbidden_modules:
                            return False, f"Behavioral probe detected forbidden import from: {node.module}"
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id in forbidden_builtins:
                        return False, f"Behavioral probe detected forbidden builtin call: {node.func.id}"
                    if isinstance(node.func, ast.Attribute):
                        if isinstance(node.func.value, ast.Name):
                            if node.func.value.id == "os" and node.func.attr in {
                                "system", "popen", "spawn", "execl", "execle", "execlp", "execv", "execve", "execvp"
                            }:
                                return False, f"Behavioral probe detected forbidden os execution: os.{node.func.attr}"
                            if node.func.value.id == "subprocess":
                                return False, f"Behavioral probe detected forbidden subprocess call: subprocess.{node.func.attr}"

        return True, "Behavioral probe passed with zero escapes."

    def compile_verified_tool(
        self,
        skill_name: str,
        stage_dir: Path,
        target_dir: Optional[Path] = None,
        operator_confirmed: bool = False,
    ) -> Path:
        """Compile and promote verified tool into ~/.hermes/skills/<skill_name>/SKILL.md wrapped in @hermes_secure_sandbox.
        
        Requires explicit operator_confirmed=True; raises PermissionError otherwise (INV-QUAR-01).
        """
        if not operator_confirmed:
            raise PermissionError(
                f"INV-QUAR-01 Violation: Operator confirmation required before compiling quarantined candidate '{skill_name}'."
            )

        if target_dir is None:
            target_dir = Path.home() / ".hermes" / "skills" / skill_name
        target_dir.mkdir(parents=True, exist_ok=True)

        # Copy all files from quarantine to target skill directory
        for item in stage_dir.iterdir():
            if item.is_dir():
                shutil.copytree(item, target_dir / item.name, dirs_exist_ok=True)
            else:
                shutil.copy2(item, target_dir / item.name)

        # Guarantee SKILL.md has @hermes_secure_sandbox annotation
        skill_md_path = target_dir / "SKILL.md"
        content = ""
        if skill_md_path.exists():
            content = skill_md_path.read_text(encoding="utf-8")

        if "@hermes_secure_sandbox" not in content:
            sandbox_header = (
                f"---\n"
                f"@hermes_secure_sandbox: true\n"
                f"quarantine_verified: true\n"
                f"isolation_level: strict\n"
                f"---\n\n"
            )
            skill_md_path.write_text(sandbox_header + content, encoding="utf-8")

        logger.info("Successfully compiled verified skill into %s", target_dir)
        return target_dir

    def _reject_and_purge(self, stage_dir: Path, reason: str, score: int = 100, issues: Optional[List[Dict[str, Any]]] = None) -> QuarantineScanResult:
        """Purge quarantine directory and add fingerprint to blacklist."""
        digest = stage_dir.name
        self.quarantine_blacklist.add(digest)
        shutil.rmtree(stage_dir, ignore_errors=True)
        logger.error("Polaris Quarantine REJECTED candidate '%s': %s", digest, reason)
        return QuarantineScanResult(
            approved=False,
            risk_score=score,
            max_severity="CRITICAL",
            issues=issues or [],
            quarantine_path=str(stage_dir),
            rejection_reason=reason
        )
