"""Hybrid Intelligence Council - Entry Point.

Initializes the system, loads configuration, and runs the
CouncilOrchestrator with monitoring, quality tracking, and
error handling.
"""

from __future__ import annotations

import asyncio
import sys

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.utils.config import get_config
from src.utils.orchestrator import CouncilOrchestrator, SessionResult

console = Console()


def _display_result(result: SessionResult) -> None:
    """Pretty-print the session result using Rich."""
    status_style = "bold green" if result.is_success else "bold red"
    status_text = "SUCCESS" if result.is_success else "FAILED"

    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Key", style="dim")
    table.add_column("Value")
    table.add_row("Session ID", result.session_id)
    table.add_row("Status", f"[{status_style}]{status_text}[/]")
    table.add_row("Elapsed", f"{result.elapsed_seconds:.1f}s")
    table.add_row("Tokens Used", str(result.total_tokens))
    table.add_row("Phases", ", ".join(result.phases_completed) or "none")

    if result.quality_scores:
        scores_str = ", ".join(
            f"{k}: {v:.2f}" for k, v in result.quality_scores.items()
        )
        table.add_row("Quality", scores_str)

    if result.errors:
        table.add_row("Errors", "; ".join(result.errors))

    console.print(Panel(table, title="Session Summary", border_style="cyan"))


async def run_council(prompt: str, timeout: float | None = None) -> SessionResult:
    """Run the full Hybrid Intelligence Council pipeline on a prompt."""
    config = get_config()
    console.print(f"[bold cyan]{config.system.name} v{config.system.version}[/]")
    console.print(f"[dim]Processing prompt: {prompt[:120]}...[/]\n")

    orchestrator = CouncilOrchestrator(config)
    result = await orchestrator.run(prompt, timeout=timeout)
    return result


def main() -> None:
    load_dotenv()

    if len(sys.argv) < 2:
        console.print("[red]Usage: python -m src.main '<your prompt>'[/]")
        sys.exit(1)

    prompt = " ".join(sys.argv[1:])
    result = asyncio.run(run_council(prompt))

    _display_result(result)

    if result.final_output:
        console.print(Panel(
            result.final_output,
            title="Final Output",
            border_style="green" if result.is_success else "red",
        ))
    else:
        console.print("[red]No output generated.[/]")

    sys.exit(0 if result.is_success else 1)


if __name__ == "__main__":
    main()
