# -*- coding: utf-8 -*-
"""
Launcher for the scintiPulses graphical interface.

Usage:
    scintipulses-gui [streamlit options]     # console script installed by pip
    python -m scintipulses.gui [options]

Extra options are forwarded to ``streamlit run`` (e.g. ``--server.port 8600``).
"""
import sys
from pathlib import Path

THEME = [
    "--theme.base=light",
    "--theme.primaryColor=#1f7fd8",
    "--theme.secondaryBackgroundColor=#f4f7fa",
    "--client.toolbarMode=viewer",
    "--browser.gatherUsageStats=false",
]


def main() -> None:
    try:
        from streamlit.web import cli as stcli
    except ImportError:
        sys.exit("The scintiPulses GUI needs extra packages. Install them with:\n"
                 "    pip install \"scintiPulses[gui]\"\n"
                 "(or: pip install streamlit plotly)")
    app = Path(__file__).resolve().with_name("app.py")
    sys.argv = ["streamlit", "run", str(app), *THEME, *sys.argv[1:]]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
