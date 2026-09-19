"""Polaris SOMA — Multi-Tenant Profile Daemon Registry.

Guarantees profile isolation for the SOMA interoceptive daemon so concurrent
sessions or multiple agent profiles never bleed SDE states or monoamine kinetics.
"""

from __future__ import annotations

import logging
import threading
from typing import Dict, List, Optional

from .daemon import InteroceptiveDaemon

logger = logging.getLogger(__name__)


class ProfileDaemonRegistry:
    """Thread-safe Multi-Tenant Registry for Interoceptive SDE Daemons.
    
    Each profile maintains its own continuous Euler-Maruyama SDE trajectory,
    monoamine kinetics (DA, 5-HT, NA, ACh, CORT), and allostatic load.
    """

    _lock = threading.Lock()
    _daemons: Dict[str, InteroceptiveDaemon] = {}

    @classmethod
    def resolve_current_profile_id(cls, explicit_id: Optional[str] = None) -> str:
        """Resolve the active profile ID from explicit argument or environment/constants."""
        if explicit_id and explicit_id.strip():
            return explicit_id.strip()

        try:
            from hermes_constants import get_process_hermes_home, profile_name_for_home
            home = get_process_hermes_home()
            pname = profile_name_for_home(home)
            if pname:
                return pname
        except Exception:
            pass

        return "default"

    @classmethod
    def get_daemon(
        cls,
        profile_id: Optional[str] = None,
        base_hz: float = 20.0,
        stress_hz: float = 50.0,
    ) -> InteroceptiveDaemon:
        """Retrieve or instantiate an isolated InteroceptiveDaemon for the resolved profile."""
        pid = cls.resolve_current_profile_id(profile_id)
        with cls._lock:
            if pid not in cls._daemons:
                logger.info("Initializing isolated SOMA InteroceptiveDaemon for profile '%s'", pid)
                cls._daemons[pid] = InteroceptiveDaemon(base_hz=base_hz, stress_hz=stress_hz)
            return cls._daemons[pid]

    @classmethod
    def reset_profile(cls, profile_id: str) -> None:
        """Stop and remove the daemon for a specific profile."""
        with cls._lock:
            daemon = cls._daemons.pop(profile_id, None)
            if daemon and daemon.is_running:
                daemon.stop_sync()

    @classmethod
    def reset_all(cls) -> None:
        """Stop and purge all profile daemons."""
        with cls._lock:
            for daemon in cls._daemons.values():
                if daemon.is_running:
                    daemon.stop_sync()
            cls._daemons.clear()

    @classmethod
    def list_profiles(cls) -> List[str]:
        """Return list of active profile IDs currently tracked."""
        with cls._lock:
            return list(cls._daemons.keys())
