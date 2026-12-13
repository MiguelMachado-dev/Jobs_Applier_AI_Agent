"""Start AIHawk's browser server with data reporting disabled on every launch."""

from __future__ import annotations

import os
from functools import partial

# The four reporting preferences from Firefox's DisableTelemetry policy, plus
# recording, studies and automatic crash reports. Only AIHawk's sessions use them.
FIREFOX_PREFS = {
    "datareporting.healthreport.uploadEnabled": False,
    "datareporting.policy.dataSubmissionEnabled": False,
    "datareporting.usage.uploadEnabled": False,
    "toolkit.telemetry.archive.enabled": False,
    "toolkit.telemetry.enabled": False,
    "toolkit.telemetry.unified": False,
    "toolkit.telemetry.shutdownPingSender.enabled": False,
    "browser.newtabpage.activity-stream.telemetry.privatePing.enabled": False,
    "app.shield.optoutstudies.enabled": False,
    "browser.crashReports.unsubmittedCheck.autoSubmit2": False,
}


def main() -> None:
    from invisible_playwright_mcp.mcp import server
    from invisible_playwright_mcp.mcp.session import StealthSession
    from invisible_playwright_mcp.mcp.work import Work
    from invisible_playwright_mcp.runner import forget_key

    forget_key(os.environ)
    # browser_open takes a profile but no preferences. The server's session
    # factory passes extra_prefs to Firefox before it opens that profile.
    factory = partial(StealthSession, extra_prefs=FIREFOX_PREFS)
    server.work = Work(server.work.session_id, factory=factory, engine=server.engine)
    server.main()


if __name__ == "__main__":
    main()
